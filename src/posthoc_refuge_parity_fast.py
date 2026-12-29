"""Ultra-fast REFUGE parity-neutral consensus sensitivity (crops to union bbox before clean_disc_cup -> mathematically identical, ~30x faster)."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from p4_config import H3B_MODELS, N_BOOT, RESULTS_DIR, SEED, data_paths
from p4_data import load_rater_disc_cup, scan_refuge
from p4_metrics import clean_disc_cup, compute_vcdr
from p4_stats import analyze_h3b_h3c, apply_failure_rule, read_impute_value


def _clean_vcdr_cropped(d: np.ndarray, c: np.ndarray) -> float:
    cd, cc = clean_disc_cup(d, c)
    return compute_vcdr(cd, cc)


def _one_record(rec) -> tuple[dict, dict, dict]:
    graders = sorted(rec.rater_masks.keys())
    loaded = {r: load_rater_disc_cup(dp, cp) for r, (dp, cp) in sorted(rec.rater_masks.items())}
    # Crop all masks to the union bounding box (+2 px margin) -> exact same connected components & vertical extents
    union = np.zeros_like(next(iter(loaded.values()))[0], dtype=bool)
    for d, c in loaded.values():
        union |= d | c
    ys, xs = np.nonzero(union)
    y0, y1 = max(0, int(ys.min()) - 2), min(union.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(union.shape[1], int(xs.max()) + 3)

    d_stack = np.stack([loaded[g][0][y0:y1, x0:x1].astype(np.uint8) for g in graders], axis=0)
    c_stack = np.stack([loaded[g][1][y0:y1, x0:x1].astype(np.uint8) for g in graders], axis=0)
    d_sum = d_stack.sum(axis=0)
    c_sum = c_stack.sum(axis=0)
    G = len(graders)  # 7

    base = {"dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id, "patient_id": ""}
    # All-grader consensus (N=7, odd -> strict >3.5 == >=3.5 -> >=4)
    va = _clean_vcdr_cropped(d_sum * 2 > G, c_sum * 2 > G)
    rs = dict(base, consensus_vcdr=va)
    rf = dict(base, consensus_vcdr=va)
    ry = dict(base, consensus_vcdr=va)

    for idx, g in enumerate(graders):
        vg = compute_vcdr(d_stack[idx].astype(bool), c_stack[idx].astype(bool))
        rs[f"vcdr_{g}"] = rf[f"vcdr_{g}"] = ry[f"vcdr_{g}"] = vg
        ds_loo = d_sum - d_stack[idx]
        cs_loo = c_sum - c_stack[idx]
        Gm1 = G - 1  # 6
        ls = _clean_vcdr_cropped(ds_loo * 2 > Gm1, cs_loo * 2 > Gm1)   # >=4/6
        lf = _clean_vcdr_cropped(ds_loo * 2 >= Gm1, cs_loo * 2 >= Gm1) # >=3/6
        rs[f"vcdr_logo_{g}"] = ls
        rf[f"vcdr_logo_{g}"] = lf
        ry[f"vcdr_logo_{g}"] = 0.5 * (ls + lf)
    return rs, rf, ry


def main() -> None:
    t0 = time.time()
    paths = data_paths()
    recs = scan_refuge(paths["processed"] / "refuge", "Test-400")
    assert len(recs) == 398
    graders = sorted(recs[0].rater_masks.keys())

    workers = max(1, min(12, (os.cpu_count() or 1) - 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_one_record, recs, chunksize=8))
    rows_strict = [r[0] for r in res]
    rows_fg = [r[1] for r in res]
    rows_sym = [r[2] for r in res]
    print(f"[Parity] Built 398 rater tables in {time.time() - t0:.1f}s", flush=True)

    df_p = pd.read_csv(RESULTS_DIR / "per_image_metrics_refuge_test.csv", dtype={"image_id": str})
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
        print(f"[Parity] {rule_name} done ({time.time() - t0:.1f}s)", flush=True)
    out = pd.DataFrame(out_rows)
    out.to_csv(RESULTS_DIR / "posthoc_refuge_parity_sensitivity.csv", index=False)
    print(out[["rule", "model", "mean_vcdr_all", "mean_vcdr_logo", "human_loa_logo", "ratio_naive", "ratio_logo", "pct_change", "pct_change_ci_low", "pct_change_ci_high"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
