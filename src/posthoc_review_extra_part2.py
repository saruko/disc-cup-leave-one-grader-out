"""Fast completion of Part B (H3a validation-LoA selection) and Part C (REFUGE parity sensitivity).
Avoids Windows DataLoader multiprocessing deadlock by preloading 400 validation tensors once.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from p4_config import H3B_MODELS, IMG_SIZE, N_BOOT, RESULTS_DIR, SEED, UNET_EPOCHS, UNET_SEEDS, data_paths
from p4_data import FundusSegDataset, load_disc_cup, load_rater_disc_cup, scan_refuge
from p4_metrics import bland_altman, clean_disc_cup, compute_vcdr, leave_one_out_consensus, majority_fusion
from p4_models import UNetDiscCup
from p4_predict import _resize_mask_to_orig, checkpoint_dir
from p4_stats import analyze_h3b_h3c, apply_failure_rule, read_e_dice_by_seed, read_impute_value


def _post_one(args):
    prob_d, prob_c, oh, ow, impute_val = args
    pd_m = _resize_mask_to_orig(prob_d, oh, ow)
    pc_m = _resize_mask_to_orig(prob_c, oh, ow)
    pd_m, pc_m = clean_disc_cup(pd_m, pc_m)
    v = compute_vcdr(pd_m, pc_m)
    return v if np.isfinite(v) else impute_val


@torch.inference_mode()
def run_h3a_val_loa_selection() -> pd.DataFrame:
    t0 = time.time()
    paths = data_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_recs = scan_refuge(paths["processed"] / "refuge", "Validation-400")
    assert len(val_recs) == 400

    # Ground-truth validation vCDR
    gt_arr = np.array([
        compute_vcdr(*clean_disc_cup(*load_disc_cup(r.consensus_disc_path, r.consensus_cup_path, invert=True)))
        for r in val_recs
    ], dtype=np.float64)

    # Preload 400 preprocessed tensors once (num_workers=0, ~1.2GB RAM)
    ds = FundusSegDataset(val_recs, train=False, img_size=IMG_SIZE)
    imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
    ohs = [int(ds[i]["orig_h"]) for i in range(len(ds))]
    ows = [int(ds[i]["orig_w"]) for i in range(len(ds))]
    print(f"[Val-LoA] Preloaded 400 images in {time.time() - t0:.1f}s", flush=True)

    model = UNetDiscCup(encoder_weights=None).to(device)
    impute_val = read_impute_value()
    e_dice_by_seed = read_e_dice_by_seed(UNET_SEEDS)
    ep_chaksu = pd.read_csv(RESULTS_DIR / "h3a_epochs_chaksu.csv")
    ep_refuge = pd.read_csv(RESULTS_DIR / "h3a_epochs_refuge_test.csv")

    rows = []
    bs = 32
    with ThreadPoolExecutor(max_workers=8) as pool:
        for s in UNET_SEEDS:
            ts = time.time()
            ckpt_root = checkpoint_dir(paths, "unet", seed=s)
            val_loas = []
            for ep in range(1, UNET_EPOCHS + 1):
                ckpt = torch.load(ckpt_root / f"epoch_{ep:02d}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model"])
                model.eval()
                prob_list = []
                for start in range(0, len(val_recs), bs):
                    x = imgs[start:start + bs].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        probs = torch.sigmoid(model(x)).float().cpu().numpy()
                    prob_list.append(probs)
                all_probs = np.concatenate(prob_list, axis=0)
                tasks = [(all_probs[i, 0], all_probs[i, 1], ohs[i], ows[i], impute_val) for i in range(len(val_recs))]
                preds = list(pool.map(_post_one, tasks))
                val_loas.append(bland_altman(np.array(preds, dtype=np.float64), gt_arr)["loa_abs95"])

            best_val_loa_ep = int(np.argmin(val_loas) + 1)
            best_val_dice_ep = int(e_dice_by_seed[s])
            print(f"[Val-LoA] Seed {s} done in {time.time() - ts:.1f}s: val_dice_ep={best_val_dice_ep}, val_loa_ep={best_val_loa_ep}", flush=True)

            for ds_name, ep_df in (("chaksu", ep_chaksu), ("refuge_test", ep_refuge)):
                sub = ep_df[ep_df["seed"] == s].set_index("epoch")
                loa_v_dice = float(sub.loc[best_val_dice_ep, "loa_abs95"])
                loa_v_loa = float(sub.loc[best_val_loa_ep, "loa_abs95"])
                best_plat_ep = int(sub[sub["is_e_loa"]].index[0])
                loa_plat_min = float(sub.loc[best_plat_ep, "loa_abs95"])
                rows.append({
                    "dataset": ds_name, "seed": s,
                    "ep_val_dice": best_val_dice_ep, "val_loa_at_val_dice": float(val_loas[best_val_dice_ep - 1]),
                    "ep_val_loa": best_val_loa_ep, "val_loa_at_val_loa": float(val_loas[best_val_loa_ep - 1]),
                    "ep_test_plateau_min": best_plat_ep,
                    "test_loa_val_dice": loa_v_dice,
                    "test_loa_val_loa": loa_v_loa,
                    "test_loa_plateau_min": loa_plat_min,
                    "rel_change_val_loa_vs_val_dice_pct": 100.0 * (loa_v_loa - loa_v_dice) / loa_v_dice,
                    "rel_excess_val_loa_over_plateau_min": (loa_v_loa - loa_plat_min) / loa_plat_min,
                })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "posthoc_h3a_val_loa_selection.csv", index=False)
    return out


def majority_tie_fg(masks: list[np.ndarray]) -> np.ndarray:
    stack = np.stack([np.asarray(m, dtype=np.uint8) for m in masks], axis=0)
    return (stack.sum(axis=0) * 2) >= len(masks)


def run_refuge_parity_sensitivity() -> pd.DataFrame:
    t0 = time.time()
    paths = data_paths()
    recs = scan_refuge(paths["processed"] / "refuge", "Test-400")
    assert len(recs) == 398
    graders = sorted(recs[0].rater_masks.keys())

    rows_strict, rows_fg, rows_sym = [], [], []
    for rec in recs:
        loaded = {r: load_rater_disc_cup(dp, cp) for r, (dp, cp) in sorted(rec.rater_masks.items())}
        base = {"dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id, "patient_id": ""}
        ad_s, ac_s = clean_disc_cup(majority_fusion([d for d, _ in loaded.values()]),
                                    majority_fusion([c for _, c in loaded.values()]))
        ad_f, ac_f = clean_disc_cup(majority_tie_fg([d for d, _ in loaded.values()]),
                                    majority_tie_fg([c for _, c in loaded.values()]))
        va_s, va_f = compute_vcdr(ad_s, ac_s), compute_vcdr(ad_f, ac_f)
        rs, rf, ry = dict(base, consensus_vcdr=va_s), dict(base, consensus_vcdr=va_f), dict(base, consensus_vcdr=0.5 * (va_s + va_f))
        for g in graders:
            vg = compute_vcdr(*loaded[g])
            rs[f"vcdr_{g}"] = rf[f"vcdr_{g}"] = ry[f"vcdr_{g}"] = vg
            ls = compute_vcdr(*leave_one_out_consensus(loaded, g, majority_fusion))
            lf = compute_vcdr(*leave_one_out_consensus(loaded, g, majority_tie_fg))
            rs[f"vcdr_logo_{g}"] = ls
            rf[f"vcdr_logo_{g}"] = lf
            ry[f"vcdr_logo_{g}"] = 0.5 * (ls + lf)
        rows_strict.append(rs); rows_fg.append(rf); rows_sym.append(ry)
    print(f"[Parity] Built rater tables in {time.time() - t0:.1f}s", flush=True)

    df_p = pd.read_csv(RESULTS_DIR / "per_image_metrics_refuge_test.csv")
    df_p = df_p[df_p["model"].isin(H3B_MODELS) & df_p["logo_grader"].isna()]
    df_p = apply_failure_rule(df_p, impute_value=read_impute_value(), mode="impute")

    out_rows = []
    for rule_name, r_rows in (("strict_majority_tie_bg", rows_strict),
                              ("majority_tie_fg", rows_fg),
                              ("symmetric_tie_vcdr", rows_sym)):
        df_r = pd.DataFrame(r_rows)
        mean_ind = float(np.mean([df_r[f"vcdr_{g}"].mean() for g in graders]))
        mean_all = float(df_r["consensus_vcdr"].mean())
        mean_logo = float(np.mean([df_r[f"vcdr_logo_{g}"].mean() for g in graders]))
        h3b, h3c, _ = analyze_h3b_h3c(df_p, df_r, n_boot=N_BOOT, seed=SEED)
        for m in H3B_MODELS:
            xb = h3b[h3b["model"] == m].iloc[0]
            xc = h3c[(h3c["model"] == m) & (h3c["scope"] == "ALL")].iloc[0]
            out_rows.append({
                "rule": rule_name, "model": m,
                "mean_vcdr_indiv": mean_ind, "mean_vcdr_all": mean_all, "mean_vcdr_logo": mean_logo,
                "human_loa_logo": float(xc["loa_human_median"]),
                "model_loa_logo": float(xc["loa_model_median"]),
                "ratio_naive": float(xb["ratio_naive"]),
                "ratio_logo": float(xb["ratio_logo"]),
                "pct_change": float(xb["pct_change"]),
                "pct_change_ci_low": float(xb["pct_change_ci_low"]),
                "pct_change_ci_high": float(xb["pct_change_ci_high"]),
                "p_value": float(xb["p_value"]),
            })
        print(f"[Parity] {rule_name} done", flush=True)
    out = pd.DataFrame(out_rows)
    out.to_csv(RESULTS_DIR / "posthoc_refuge_parity_sensitivity.csv", index=False)
    return out


if __name__ == "__main__":
    print("=== B. H3a Validation-LoA Selection ===", flush=True)
    val_df = run_h3a_val_loa_selection()
    print(val_df.to_string(index=False), flush=True)

    print("\n=== C. REFUGE Parity-Neutral Sensitivity ===", flush=True)
    par_df = run_refuge_parity_sensitivity()
    print(par_df[["rule", "model", "mean_vcdr_all", "mean_vcdr_logo", "human_loa_logo", "ratio_naive", "ratio_logo", "pct_change", "pct_change_ci_low", "pct_change_ci_high"]].to_string(index=False), flush=True)
