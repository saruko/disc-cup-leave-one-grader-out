"""Post hoc analyses that need the images and trained models under PLAN4_DATA:
1. Chákṣu Remidio near-identical 269 images retained: run inference for U-Net, nnU-Net,
   RETFound-Frozen, RETFound-LoRA and compute H3c (Remidio n=1,066) and H3b (Chákṣu n=1,330).
2. H3a validation-LoA checkpoint selection: evaluate all 3 seeds x 40 epochs of U-Net on
   REFUGE Validation-400 (fused masks) to find ep_best_val_loa, then compare test LoA on
   Chákṣu and REFUGE test set against ep_best_val_dice and ep_best_test_loa.
3. REFUGE test set (n=398) parity-neutral consensus sensitivity: compare strict majority (>50%),
   tie-to-foreground (>=50%), and symmetric tie-breaking (mean vCDR of >50% and >=50%).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from p4_config import (
    CHAKSU_DUPLICATE_IMAGES,
    CHAKSU_EXCLUDED_IMAGES,
    CHAKSU_NEAR_COPY_IMAGES,
    H3B_MODELS,
    H3C_CONFIRMATORY_DEVICE,
    H3C_MODELS,
    IMG_SIZE,
    N_BOOT,
    NNUNET_DATASET_ID,
    NNUNET_FOLDS,
    RESULTS_DIR,
    SEED,
    UNET_EPOCHS,
    UNET_SEEDS,
    data_paths,
)
from p4_data import FundusSegDataset, load_disc_cup, load_rater_disc_cup, scan_chaksu, scan_refuge
from p4_metrics import (
    bland_altman,
    clean_disc_cup,
    compute_vcdr,
    enforce_cup_in_disc,
    leave_one_out_consensus,
    majority_fusion,
)
from p4_models import RETFoundUNETR, UNetDiscCup
from p4_nnunet import _nnunet_env, _run_nnunet, _save_rgb_channels, probs_to_disc_cup
from p4_predict import _resize_mask_to_orig, checkpoint_dir, predict_torch_model
from p4_stats import (
    analyze_h3b_h3c,
    apply_failure_rule,
    confirmatory_family,
    confirmatory_h3c,
    read_e_dice_by_seed,
    read_impute_value,
)


def _eval_pred_vcdr(pred_dir: Path, recs) -> pd.DataFrame:
    rows = []
    for rec in recs:
        pd_m = np.array(Image.open(pred_dir / f"{rec.image_id}_disc.png")) > 127
        pc_m = np.array(Image.open(pred_dir / f"{rec.image_id}_cup.png")) > 127
        pd_m, pc_m = clean_disc_cup(pd_m, pc_m)
        v = compute_vcdr(pd_m, pc_m)
        rows.append({
            "dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id,
            "patient_id": rec.patient_id or "", "logo_grader": np.nan,
            "vcdr_pred": v, "model_failed": bool(not np.isfinite(v)),
        })
    return pd.DataFrame(rows)


def run_nearcopy_models() -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = data_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load only the 269 near-copy Remidio images
    all_recs = scan_chaksu(paths["processed"] / "chaksu", excluded_images=CHAKSU_EXCLUDED_IMAGES | CHAKSU_DUPLICATE_IMAGES)
    nc_recs = [r for r in all_recs if r.image_id in CHAKSU_NEAR_COPY_IMAGES]
    assert len(nc_recs) == 269, f"Expected 269 near-copy images, got {len(nc_recs)}"

    nc_pred_root = paths["preds"] / "chaksu_nearcopy"
    for m_name in ("unet_best", "retfound_frozen", "retfound_lora"):
        out_dir = nc_pred_root / m_name
        if not (out_dir.exists() and len(list(out_dir.glob("*_disc.png"))) == len(nc_recs)):
            print(f"[NearCopy] Predicting {m_name} on {len(nc_recs)} images...")
            if m_name == "unet_best":
                m = UNetDiscCup(encoder_weights=None)
                ckpt = torch.load(checkpoint_dir(paths, "unet") / "best.pt", map_location="cpu", weights_only=False)
            else:
                mode = "frozen" if m_name == "retfound_frozen" else "lora"
                m = RETFoundUNETR(mode=mode, ckpt_path=None, img_size=IMG_SIZE)
                ckpt = torch.load(checkpoint_dir(paths, m_name) / "best.pt", map_location="cpu", weights_only=False)
            m.load_state_dict(ckpt["model"])
            predict_torch_model(m, nc_recs, out_dir, device)

    # nnU-Net prediction on 269 images
    nn_out = nc_pred_root / "nnunet"
    if not (nn_out.exists() and len(list(nn_out.glob("*_disc.png"))) == len(nc_recs)):
        print(f"[NearCopy] Predicting nnunet on {len(nc_recs)} images...")
        in_dir = paths["root"] / "nnunet" / "inputs_chaksu_nearcopy"
        raw_out = paths["root"] / "nnunet" / "out_chaksu_nearcopy"
        in_dir.mkdir(parents=True, exist_ok=True)
        raw_out.mkdir(parents=True, exist_ok=True)
        orig_hw = {r.image_id: _save_rgb_channels(r.image_path, in_dir, r.image_id) for r in nc_recs}
        _run_nnunet(
            ["nnUNetv2_predict", "-i", str(in_dir), "-o", str(raw_out),
             "-d", str(NNUNET_DATASET_ID), "-c", "2d", "-f", *[str(f) for f in NNUNET_FOLDS],
             "--save_probabilities"],
            env=_nnunet_env(paths), check=True,
        )
        nn_out.mkdir(parents=True, exist_ok=True)
        for rec in nc_recs:
            probs = np.load(raw_out / f"{rec.image_id}.npz")["probabilities"]
            disc, cup = probs_to_disc_cup(probs, *orig_hw[rec.image_id])
            Image.fromarray(disc.astype(np.uint8) * 255).save(nn_out / f"{rec.image_id}_disc.png")
            Image.fromarray(cup.astype(np.uint8) * 255).save(nn_out / f"{rec.image_id}_cup.png")

    # Combine primary + near-copy rater & model predictions
    df_r_prim = pd.read_csv(RESULTS_DIR / "rater_vcdr_chaksu.csv")
    df_r_nc = pd.read_csv(RESULTS_DIR / "rater_vcdr_chaksu_nearcopy.csv")
    df_r_all = pd.concat([df_r_prim, df_r_nc], ignore_index=True)

    df_p_prim = pd.read_csv(RESULTS_DIR / "per_image_metrics_chaksu.csv")
    df_p_prim = df_p_prim[df_p_prim["model"].isin(H3B_MODELS) & df_p_prim["logo_grader"].isna()][
        ["dataset", "device", "image_id", "patient_id", "model", "logo_grader", "vcdr_pred", "model_failed"]
    ]
    nc_dfs = []
    for m_name in H3B_MODELS:
        d = _eval_pred_vcdr(nc_pred_root / m_name, nc_recs)
        d["model"] = m_name
        nc_dfs.append(d)
    df_p_all = pd.concat([df_p_prim, *nc_dfs], ignore_index=True)
    df_p_all = apply_failure_rule(df_p_all, impute_value=read_impute_value(), mode="impute")

    h3b, h3c, _ = analyze_h3b_h3c(df_p_all, df_r_all, n_boot=N_BOOT, seed=SEED)
    h3c_agg = confirmatory_h3c(h3c)
    # Recompute Holm across the 17-test family using primary H3d/H3e + updated H3b/H3c
    h3d_orig = pd.read_csv(RESULTS_DIR / "h3d_hard_and_threshold_chaksu.csv")
    h3e_orig = pd.read_csv(RESULTS_DIR / "h3e_medsam2_bias_chaksu.csv")
    fam = confirmatory_family(h3b, h3c, h3c_agg, h3d_orig, h3e_orig)

    h3c_rem = h3c[(h3c["scope"] == H3C_CONFIRMATORY_DEVICE) & h3c["model"].isin(H3C_MODELS)].merge(
        fam[fam["hypothesis"] == "H3c"][["model", "p_holm", "reject_holm"]], on="model", how="left"
    )
    h3b_out = h3b[h3b["model"].isin(H3B_MODELS)].merge(
        fam[fam["hypothesis"] == "H3b"][["model", "p_holm", "reject_holm"]], on="model", how="left"
    )
    h3c_rem.to_csv(RESULTS_DIR / "posthoc_nearcopy_h3c_chaksu.csv", index=False)
    h3b_out.to_csv(RESULTS_DIR / "posthoc_nearcopy_h3b_chaksu.csv", index=False)
    return h3c_rem, h3b_out


@torch.inference_mode()
def run_h3a_val_loa_selection() -> pd.DataFrame:
    paths = data_paths()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_recs = scan_refuge(paths["processed"] / "refuge", "Validation-400")
    assert len(val_recs) == 400

    # Ground-truth validation vCDR (fused masks, cleaned identically to main pipeline)
    gt_vcdr = {}
    for rec in val_recs:
        td, tc = load_disc_cup(rec.consensus_disc_path, rec.consensus_cup_path, invert=True)
        td, tc = clean_disc_cup(td, tc)
        gt_vcdr[rec.image_id] = compute_vcdr(td, tc)
    gt_arr = np.array([gt_vcdr[r.image_id] for r in val_recs], dtype=np.float64)

    ds = FundusSegDataset(val_recs, train=False, img_size=IMG_SIZE)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    model = UNetDiscCup(encoder_weights=None).to(device)
    impute_val = read_impute_value()
    e_dice_by_seed = read_e_dice_by_seed(UNET_SEEDS)

    ep_chaksu = pd.read_csv(RESULTS_DIR / "h3a_epochs_chaksu.csv")
    ep_refuge = pd.read_csv(RESULTS_DIR / "h3a_epochs_refuge_test.csv")

    rows = []
    for s in UNET_SEEDS:
        ckpt_root = checkpoint_dir(paths, "unet", seed=s)
        val_loas = []
        for ep in range(1, UNET_EPOCHS + 1):
            ckpt = torch.load(ckpt_root / f"epoch_{ep:02d}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            model.eval()
            preds = []
            for batch in loader:
                x = batch["image"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    probs = torch.sigmoid(model(x)).float().cpu().numpy()
                for i in range(probs.shape[0]):
                    oh, ow = int(batch["orig_h"][i]), int(batch["orig_w"][i])
                    pd_m = _resize_mask_to_orig(probs[i, 0], oh, ow)
                    pc_m = _resize_mask_to_orig(probs[i, 1], oh, ow)
                    pd_m, pc_m = clean_disc_cup(pd_m, pc_m)
                    v = compute_vcdr(pd_m, pc_m)
                    preds.append(v if np.isfinite(v) else impute_val)
            ba = bland_altman(np.array(preds, dtype=np.float64), gt_arr)
            val_loas.append(ba["loa_abs95"])

        best_val_loa_ep = int(np.argmin(val_loas) + 1)
        best_val_dice_ep = int(e_dice_by_seed[s])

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
    """Pixel-wise majority vote with ties set to foreground (>= N/2)."""
    stack = np.stack([np.asarray(m, dtype=np.uint8) for m in masks], axis=0)
    return (stack.sum(axis=0) * 2) >= len(masks)


def run_refuge_parity_sensitivity() -> pd.DataFrame:
    paths = data_paths()
    recs = scan_refuge(paths["processed"] / "refuge", "Test-400")
    assert len(recs) == 398
    graders = sorted(recs[0].rater_masks.keys())

    # Build rater vCDR tables for strict (>50%), tie_fg (>=50%), and symmetric_tie (average vCDR)
    rows_strict, rows_fg, rows_sym = [], [], []
    for rec in recs:
        loaded = {r: load_rater_disc_cup(dp, cp) for r, (dp, cp) in sorted(rec.rater_masks.items())}
        base = {"dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id, "patient_id": ""}
        # All-grader consensus (N=7, odd -> strict == tie_fg)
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

    df_p = pd.read_csv(RESULTS_DIR / "per_image_metrics_refuge_test.csv")
    df_p = df_p[df_p["model"].isin(H3B_MODELS) & df_p["logo_grader"].isna()]
    df_p = apply_failure_rule(df_p, impute_value=read_impute_value(), mode="impute")

    out_rows = []
    for rule_name, r_rows in (("strict_majority_tie_bg", rows_strict),
                              ("majority_tie_fg", rows_fg),
                              ("symmetric_tie_vcdr", rows_sym)):
        df_r = pd.DataFrame(r_rows)
        # Compute mean vCDR of individual graders, C_all, and C_{-g}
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
    out = pd.DataFrame(out_rows)
    out.to_csv(RESULTS_DIR / "posthoc_refuge_parity_sensitivity.csv", index=False)
    return out


if __name__ == "__main__":
    print("=== A. Near-copy retained (Chákṣu Remidio n=1,066) ===")
    h3c_nc, h3b_nc = run_nearcopy_models()
    print(h3c_nc[["model", "n", "loa_human_median", "loa_model_median", "loa_diff", "loa_diff_ci_low", "loa_diff_ci_high", "p_holm", "reject_holm"]].to_string(index=False))
    print(h3b_nc[["model", "n", "ratio_naive", "ratio_logo", "pct_change", "pct_change_ci_low", "pct_change_ci_high", "p_holm", "reject_holm"]].to_string(index=False))

    print("\n=== B. H3a Validation-LoA Selection ===")
    val_df = run_h3a_val_loa_selection()
    print(val_df.to_string(index=False))

    print("\n=== C. REFUGE Parity-Neutral Sensitivity ===")
    par_df = run_refuge_parity_sensitivity()
    print(par_df[["rule", "model", "mean_vcdr_all", "mean_vcdr_logo", "human_loa_logo", "ratio_naive", "ratio_logo", "pct_change", "pct_change_ci_low", "pct_change_ci_high"]].to_string(index=False))
