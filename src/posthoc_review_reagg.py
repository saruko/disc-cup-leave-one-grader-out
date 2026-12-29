"""Post-hoc re-aggregations from existing result CSVs (part 2: bias/scatter, cluster-all-17, PAPILA demographics)."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from p4_config import (
    ALPHA,
    H3B_MODELS,
    H3C_CLUSTER_INFLATION_THEORETICAL,
    H3C_CONFIRMATORY_DEVICE,
    H3C_MODELS,
    H3C_NONINF_MARGIN,
    H3D_MODELS,
    H3D_VCDR_THRESHOLDS,
    H3E_BIAS_THRESHOLD,
    H3E_CONFIRMATORY_MODEL,
    N_BOOT,
    RESULTS_DIR,
    SEED,
    data_paths,
)
from p4_metrics import bland_altman, compute_logo_summary, compute_naive_ratio, model_vcdr_for
from p4_stats import (
    _extract_rater_dicts,
    _logo_fn,
    _subset_model,
    apply_failure_rule,
    bootstrap_ci,
    cluster_ids_from,
    disagreement_rate,
    hard_case_ids,
    holm_bonferroni,
    merge_model,
    model_vector,
    p_lower_above,
    p_two_sided,
    p_upper_below,
    read_impute_value,
)


def _grader_names(df_r: pd.DataFrame) -> list[str]:
    return sorted(
        c[len("vcdr_"):]
        for c in df_r.columns
        if c.startswith("vcdr_") and not c.startswith("vcdr_logo_") and not c.startswith("vcdr_pred")
    )


def run_bias_scatter() -> pd.DataFrame:
    impute_val = read_impute_value()
    rows = []
    for ds in ("chaksu", "refuge_test", "papila"):
        for suf, rule in (("", "majority_vote"), ("_staple", "staple")):
            df_r = pd.read_csv(RESULTS_DIR / f"rater_vcdr_{ds}{suf}.csv")
            df_p = pd.read_csv(RESULTS_DIR / f"per_image_metrics_{ds}{suf}.csv")
            df_p = apply_failure_rule(df_p, impute_value=impute_val, mode="impute")
            graders = _grader_names(df_r)

            if len(graders) == 2:
                g1, g2 = graders
                ba = bland_altman(df_r[f"vcdr_{g1}"].to_numpy(float), df_r[f"vcdr_{g2}"].to_numpy(float))
                rows.append({
                    "dataset": ds, "consensus": rule, "model": "human_logo", "n": len(df_r),
                    "bias": ba["bias"], "abs_bias": abs(ba["bias"]), "loa_half": ba["loa_half"], "loa_abs95": ba["loa_abs95"],
                })
            else:
                h_bias, h_abs, h_half, h_loa = [], [], [], []
                for g in graders:
                    ba = bland_altman(df_r[f"vcdr_{g}"].to_numpy(float), df_r[f"vcdr_logo_{g}"].to_numpy(float))
                    h_bias.append(ba["bias"]); h_abs.append(abs(ba["bias"]))
                    h_half.append(ba["loa_half"]); h_loa.append(ba["loa_abs95"])
                rows.append({
                    "dataset": ds, "consensus": rule, "model": "human_logo", "n": len(df_r),
                    "bias": float(np.median(h_bias)), "abs_bias": float(np.median(h_abs)),
                    "loa_half": float(np.median(h_half)), "loa_abs95": float(np.median(h_loa)),
                })
                p_bias, p_abs, p_half, p_loa = [], [], [], []
                for i in range(len(graders)):
                    for j in range(i + 1, len(graders)):
                        ba = bland_altman(df_r[f"vcdr_{graders[i]}"].to_numpy(float),
                                          df_r[f"vcdr_{graders[j]}"].to_numpy(float))
                        p_bias.append(ba["bias"]); p_abs.append(abs(ba["bias"]))
                        p_half.append(ba["loa_half"]); p_loa.append(ba["loa_abs95"])
                rows.append({
                    "dataset": ds, "consensus": rule, "model": "human_pairwise", "n": len(df_r),
                    "bias": float(np.median(p_bias)), "abs_bias": float(np.median(p_abs)),
                    "loa_half": float(np.median(p_half)), "loa_abs95": float(np.median(p_loa)),
                })

            for model in ("unet_best", "nnunet", "retfound_frozen", "retfound_lora", "medsam2_auto", "medsam2_oracle"):
                gm = df_p[df_p["model"] == model]
                if gm.empty:
                    continue
                merged = merge_model(gm, df_r)
                m_v = model_vector(merged)
                m_bias, m_abs, m_half, m_loa = [], [], [], []
                for g in graders:
                    mv = model_vcdr_for(m_v, g)
                    rv = merged[f"vcdr_{g}" if len(graders) == 2 else f"vcdr_logo_{g}"].to_numpy(float)
                    if len(graders) > 2:
                        valid = np.isfinite(merged[f"vcdr_{g}"].to_numpy(float)) & np.isfinite(rv) & np.isfinite(mv)
                    else:
                        valid = np.isfinite(rv) & np.isfinite(mv)
                    ba = bland_altman(mv[valid], rv[valid])
                    m_bias.append(ba["bias"]); m_abs.append(abs(ba["bias"]))
                    m_half.append(ba["loa_half"]); m_loa.append(ba["loa_abs95"])
                agg_fn = np.mean if len(graders) == 2 else np.median
                rows.append({
                    "dataset": ds, "consensus": rule, "model": f"{model}_logo", "n": len(merged),
                    "bias": float(agg_fn(m_bias)), "abs_bias": float(agg_fn(m_abs)),
                    "loa_half": float(agg_fn(m_half)), "loa_abs95": float(agg_fn(m_loa)),
                })
                if model != "medsam2_oracle" and "consensus_vcdr" in merged.columns:
                    mv = merged["vcdr_pred"].to_numpy(float)
                    rv = merged["consensus_vcdr"].to_numpy(float)
                    ba = bland_altman(mv, rv)
                    rows.append({
                        "dataset": ds, "consensus": rule, "model": f"{model}_all", "n": len(merged),
                        "bias": ba["bias"], "abs_bias": abs(ba["bias"]),
                        "loa_half": ba["loa_half"], "loa_abs95": ba["loa_abs95"],
                    })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "posthoc_bias_scatter.csv", index=False)
    return out


def run_cluster_all_chaksu() -> pd.DataFrame:
    impute_val = read_impute_value()
    df_r = pd.read_csv(RESULTS_DIR / "rater_vcdr_chaksu.csv")
    df_p = pd.read_csv(RESULTS_DIR / "per_image_metrics_chaksu.csv")
    df_p = apply_failure_rule(df_p, impute_value=impute_val, mode="impute")
    infl = pd.read_csv(RESULTS_DIR / "h3c_cluster_inflation_chaksu.csv")
    r_emp = float(max(1.0, infl["ratio"].dropna().max()))

    tests = []

    # H3b: 4 models
    for model in H3B_MODELS:
        gm = df_p[df_p["model"] == model]
        merged = merge_model(gm, df_r)
        m_v = model_vector(merged)
        rv_d, lv_d = _extract_rater_dicts(merged)
        all_v = merged["consensus_vcdr"].to_numpy(float)
        cids = cluster_ids_from(merged)

        def _shift(ix, mv=m_v, rvd=rv_d, lvd=lv_d, av=all_v):
            r_sub = {k: v[ix] for k, v in rvd.items()}
            l_sub = {k: v[ix] for k, v in lvd.items()}
            m_sub = _subset_model(mv, ix)
            logo = compute_logo_summary(m_sub, r_sub, l_sub)["ratio_logo"]
            naive = compute_naive_ratio(m_sub, av[ix], r_sub)["ratio_naive"]
            return 100.0 * (logo - naive) / naive

        ci = bootstrap_ci(_shift, len(merged), n_boot=N_BOOT, seed=SEED, cluster_ids=cids)
        tests.append({"hypothesis": "H3b", "model": model, "metric": "pct_change",
                      "point": ci["point"], "boot": ci["boot"], "kind": "two_sided", "bound": 0.0})

    # H3c: 3 models on Remidio
    for model in H3C_MODELS:
        gm = df_p[(df_p["model"] == model) & (df_p["device"] == H3C_CONFIRMATORY_DEVICE)]
        dr = df_r[df_r["device"] == H3C_CONFIRMATORY_DEVICE]
        merged = merge_model(gm, dr)
        m_v = model_vector(merged)
        rv_d, lv_d = _extract_rater_dicts(merged)
        cids = cluster_ids_from(merged)
        ci = bootstrap_ci(_logo_fn(m_v, rv_d, lv_d, "loa_diff"), len(merged), n_boot=N_BOOT, seed=SEED, cluster_ids=cids)
        tests.append({"hypothesis": "H3c", "model": model, "metric": "noninferior_Remidio",
                      "point": ci["point"], "boot": ci["boot"], "kind": "upper_below", "bound": H3C_NONINF_MARGIN})

    # H3d: 3 models x (extreme_disc_loa_diff, disagree_th0.6, disagree_th0.7)
    ext_ids, _ = hard_case_ids(df_r)
    for model in H3D_MODELS:
        gm = df_p[df_p["model"] == model]
        merged = merge_model(gm, df_r)
        sub_ext = merged[merged["image_id"].isin(ext_ids)].reset_index(drop=True)
        m_ext = model_vector(sub_ext)
        rv_ext, lv_ext = _extract_rater_dicts(sub_ext)
        ci = bootstrap_ci(_logo_fn(m_ext, rv_ext, lv_ext, "loa_diff"), len(sub_ext), n_boot=N_BOOT, seed=SEED,
                          cluster_ids=cluster_ids_from(sub_ext))
        tests.append({"hypothesis": "H3d", "model": model, "metric": "extreme_disc_loa_diff",
                      "point": ci["point"], "boot": ci["boot"], "kind": "two_sided", "bound": 0.0})

        cids_all = cluster_ids_from(merged)
        m_arr = merged["vcdr_pred"].to_numpy(float)
        graders = _grader_names(merged)
        r_mat = np.column_stack([merged[f"vcdr_{g}"].to_numpy(float) for g in graders])
        for th in H3D_VCDR_THRESHOLDS:
            def _dis(ix, th=th, ma=m_arr, rm=r_mat):
                m_sub, r_sub = ma[ix], rm[ix]
                m_rates = [disagreement_rate(m_sub, r_sub[:, j], th) for j in range(r_sub.shape[1])]
                h_rates = [disagreement_rate(r_sub[:, i], r_sub[:, j], th)
                           for i in range(r_sub.shape[1]) for j in range(i + 1, r_sub.shape[1])]
                return float(np.nanmean(m_rates) - np.nanmean(h_rates))
            ci = bootstrap_ci(_dis, len(merged), n_boot=N_BOOT, seed=SEED, cluster_ids=cids_all)
            tests.append({"hypothesis": "H3d", "model": model, "metric": f"disagree_th{th:.1f}",
                          "point": ci["point"], "boot": ci["boot"], "kind": "two_sided", "bound": 0.0})

    # H3e: medsam2_auto joint
    gm = df_p[df_p["model"] == H3E_CONFIRMATORY_MODEL]
    merged = merge_model(gm, df_r)
    m_v = model_vector(merged)
    rv_d, lv_d = _extract_rater_dicts(merged)
    cids = cluster_ids_from(merged)
    ci_b = bootstrap_ci(_logo_fn(m_v, rv_d, lv_d, "bias_model_median"), len(merged), n_boot=N_BOOT, seed=SEED, cluster_ids=cids)
    ci_d = bootstrap_ci(_logo_fn(m_v, rv_d, lv_d, "loa_diff"), len(merged), n_boot=N_BOOT, seed=SEED, cluster_ids=cids)
    tests.append({"hypothesis": "H3e", "model": H3E_CONFIRMATORY_MODEL, "metric": "bias_and_inferior",
                  "point": ci_b["point"], "boot": ci_b["boot"],
                  "point2": ci_d["point"], "boot2": ci_d["boot"], "kind": "h3e_joint", "bound": H3E_BIAS_THRESHOLD})

    rows = []
    for label, r in (("empirical", r_emp), ("theoretical_sqrt2", H3C_CLUSTER_INFLATION_THEORETICAL)):
        p_raws, recs = [], []
        for t in tests:
            b1 = t["point"] + r * (t["boot"] - t["point"])
            lo, hi = float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))
            if t["kind"] == "two_sided":
                p = p_two_sided(b1, t["bound"])
            elif t["kind"] == "upper_below":
                p = p_upper_below(b1, t["bound"])
            else:
                b2 = t["point2"] + r * (t["boot2"] - t["point2"])
                p = max(p_upper_below(b1, H3E_BIAS_THRESHOLD), p_lower_above(b2, H3C_NONINF_MARGIN))
            p_raws.append(p)
            recs.append({
                "inflation": label, "r": r,
                "hypothesis": t["hypothesis"], "model": t["model"], "metric": t["metric"],
                "point": t["point"], "ci_low": lo, "ci_high": hi, "p_raw": p,
            })
        p_holms = holm_bonferroni(p_raws)
        for rec, ph in zip(recs, p_holms):
            rec["p_holm"] = float(ph)
            rec["reject_holm"] = bool(ph < ALPHA)
            rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "posthoc_cluster_all_chaksu.csv", index=False)
    return out


def run_papila_demographics() -> dict:
    data_root = data_paths()["root"]
    manifest = json.loads((data_root / "processed" / "papila" / "manifest.json").read_text(encoding="utf-8"))
    df_m = pd.DataFrame(manifest)
    diag_eye = df_m["diagnosis"].value_counts().sort_index().to_dict()
    diag_pat = df_m.groupby("patient_id")["diagnosis"].max().value_counts().sort_index().to_dict()

    zip_path = data_root / "raw" / "papila" / "PAPILA.zip"
    info = {"n_eyes": len(df_m), "n_patients": int(df_m["patient_id"].nunique()),
            "diagnosis_eyes": {str(k): int(v) for k, v in diag_eye.items()},
            "diagnosis_patients_max": {str(k): int(v) for k, v in diag_pat.items()}}
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            clin_files = [n for n in zf.namelist() if "ClinicalData" in n and n.endswith(".xlsx")]
            dfs = []
            for cf in clin_files:
                with zf.open(cf) as fh:
                    df = pd.read_excel(fh, skiprows=1)
                    # 見出しは3行。3行目の ID 列見出しの行を患者として数えないよう除く
                    df = df.rename(columns={df.columns[0]: "ID"})
                    dfs.append(df[df["ID"] != "ID"])
            if dfs:
                cdf = pd.concat(dfs, ignore_index=True)
                id_col = [c for c in cdf.columns if "ID" in str(c).upper()][0]
                age_col = [c for c in cdf.columns if "AGE" in str(c).upper()][0]
                sex_col = [c for c in cdf.columns if "GENDER" in str(c).upper() or "SEX" in str(c).upper()][0]
                pat_df = cdf.drop_duplicates(subset=[id_col])
                ages = pd.to_numeric(pat_df[age_col], errors="coerce").dropna()
                sex_counts = pat_df[sex_col].value_counts(dropna=False).to_dict()
                info["age_mean"] = float(ages.mean())
                info["age_sd"] = float(ages.std(ddof=1))
                info["age_median"] = float(ages.median())
                info["age_iqr"] = [float(ages.quantile(0.25)), float(ages.quantile(0.75))]
                info["age_min_max"] = [float(ages.min()), float(ages.max())]
                info["sex_counts_raw"] = {str(k): int(v) for k, v in sex_counts.items()}
                info["n_clinical_patients"] = int(len(pat_df))
    (RESULTS_DIR / "posthoc_papila_demographics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    print("=== 1. Bias & Scatter ===")
    bs = run_bias_scatter()
    print(bs[bs["dataset"].isin(["chaksu", "refuge_test"]) & bs["model"].isin(["human_logo", "human_pairwise", "unet_best_logo", "nnunet_logo", "retfound_frozen_logo", "retfound_lora_logo"])].to_string(index=False))

    print("\n=== 2. Cluster Inflation All 17 Chákṣu Tests ===")
    cl = run_cluster_all_chaksu()
    orig = pd.read_csv(RESULTS_DIR / "confirmatory_holm_chaksu.csv")[["hypothesis", "model", "metric", "p_holm", "reject_holm"]].rename(columns={"p_holm": "p_holm_orig", "reject_holm": "reject_orig"})
    m = cl.merge(orig, on=["hypothesis", "model", "metric"], how="left")
    print(m[m["reject_holm"] != m["reject_orig"]][["inflation", "hypothesis", "model", "metric", "p_holm_orig", "p_holm", "reject_orig", "reject_holm"]].to_string(index=False))
    print("(Total changed rows:", int((m["reject_holm"] != m["reject_orig"]).sum()), ")")

    print("\n=== 3. PAPILA Demographics ===")
    print(json.dumps(run_papila_demographics(), indent=2))
