"""
事後解析：比の変化の分解、vCDR の算術平均による合議、評価者を1人ずつ除いた解析（既存の結果だけを使用、学習・推論なし）。

算出項目:
1. 非対称比較 -> LOGO の比の増加倍率の恒等式分解:
   total_mult = model_mult * denom_mult
   ここで model_mult = Model_LOGO_LoA / Model_AllConsensus_LoA
          denom_mult = Pairwise_LoA / Human_LOGO_LoA
   Chaksu については全機種 (n=1,061) に加え Remidio のみ (n=797) も算出し、
   Graders scored as models (Remidio のみ) との対比ができるようにする。
2. 第3の合議規則: 各評価者の vCDR の単純算術平均 (mean_vcdr)
   - 全評価者の算術平均 vs 1人抜き算術平均で、4モデルの比・増加率と
     Graders scored as models (Remidio, REFUGE) を 10,000回ブートストラップで算出。
3. 評価者1人抜き感度分析 (grader-removal sensitivity):
   - Chaksu Remidio (5人 -> 4人×5通り) と REFUGE (7人 -> 6人×7通り) で、
     1人除いたときに4モデルの増加率 (Majority vote) がどの範囲に入るかを算出。
4. REFUGE 7名分の個別内訳 (Majority vote vs STAPLE, 除外前分母 vs 全ペア分母)。

使い方 (plan4/src で):
  python posthoc_ratio_decomposition.py
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from p4_config import N_BOOT, RESULTS_DIR, SEED, data_paths
from p4_stats import apply_failure_rule, read_impute_value

MODELS = ("unet_best", "nnunet", "retfound_frozen", "retfound_lora")


def loa_boot(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """d: (n,) の差、w: (B, n) の再抽出重み。戻り値 (B,) の |平均| + 1.96 SD（ddof=1）。"""
    n = w.sum(axis=1)  # 患者単位の再抽出では反復ごとに枚数が変わる
    m = w @ d / n
    var = (w @ (d ** 2) / n - m ** 2) * n / (n - 1)
    return np.abs(m) + 1.96 * np.sqrt(np.maximum(var, 0.0))


def make_boot_weights(df_rater: pd.DataFrame, seed: int = SEED, n_boot: int = N_BOOT) -> np.ndarray:
    """p4_stats と同じ規則：patient_id がある画像は患者単位、ない画像は画像単位で再抽出し、各画像の抽出回数を返す。"""
    pid = df_rater["patient_id"]
    key = np.where(pid.notna(), "p" + pid.astype(str), "i" + df_rater["image_id"].astype(str))
    _, cl = np.unique(key, return_inverse=True)
    n = cl.max() + 1
    rng = np.random.default_rng(seed)
    count = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)])
    w = count[:, cl]
    return w


def summ(x: np.ndarray) -> dict:
    return {
        "estimate": float(x[0]),
        "ci_low": float(np.percentile(x[1:], 2.5)),
        "ci_high": float(np.percentile(x[1:], 97.5)),
    }


def load_dataset(ds: str, rule: str, device_filter: str | None = None):
    suf = "" if rule == "majority" else "_staple"
    rdf = pd.read_csv(RESULTS_DIR / f"rater_vcdr_{ds}{suf}.csv", dtype={"image_id": str})
    if device_filter is not None:
        rdf = rdf[rdf["device"] == device_filter].copy()
    rdf = rdf.sort_values("image_id").reset_index(drop=True)
    ids = rdf["image_id"].tolist()

    pm = pd.read_csv(RESULTS_DIR / f"per_image_metrics_{ds}{suf}.csv", dtype={"image_id": str})
    pm = apply_failure_rule(pm[pm["model"].isin(MODELS)], impute_value=read_impute_value(), mode="impute")
    preds = {}
    for m in MODELS:
        sub = pm[pm["model"] == m].set_index("image_id").loc[ids, "vcdr_pred"].to_numpy()
        preds[m] = sub

    gcols = sorted([c for c in rdf.columns if c.startswith("vcdr_") and not c.startswith("vcdr_logo_")])
    return rdf, gcols, preds


def run_decomposition(rows: list[dict]) -> None:
    for ds, dev_list in (("chaksu", [None, "Remidio", "Forus", "Bosch"]), ("refuge_test", [None])):
        for dev in dev_list:
            scope = dev if dev else "ALL"
            for rule in ("majority", "staple"):
                rdf, gcols, preds = load_dataset(ds, rule, dev)
                w = make_boot_weights(rdf)
                def calc_loa(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
                    mask = ~np.isnan(a_arr) & ~np.isnan(b_arr)
                    if mask.all():
                        return loa_boot(a_arr - b_arr, w)
                    # サブセットのブートストラップは w の該当列を使う（p4_stats 相当の条件付きではなく非NaN部分）
                    wm = w[:, mask]
                    # ゼロ除算防止
                    d_m = (a_arr - b_arr)[mask]
                    m_b = (wm @ d_m) / np.maximum(wm.sum(axis=1), 1)
                    # ddof=1 近似
                    s_w = np.maximum(wm.sum(axis=1), 2)
                    var_b = ((wm @ (d_m ** 2)) / s_w - m_b ** 2) * s_w / (s_w - 1)
                    return np.abs(m_b) + 1.96 * np.sqrt(np.maximum(var_b, 0.0))

                pair_list = []
                for a, b in itertools.combinations(gcols, 2):
                    if (rdf[a].notna() & rdf[b].notna()).any():
                        pair_list.append(calc_loa(rdf[a].to_numpy(), rdf[b].to_numpy()))
                pair_med = np.median(pair_list, axis=0)

                hum_logo_list = []
                for gc in gcols:
                    g = gc.replace("vcdr_", "")
                    lc = f"vcdr_logo_{g}"
                    if (rdf[gc].notna() & rdf[lc].notna()).any():
                        hum_logo_list.append(calc_loa(rdf[gc].to_numpy(), rdf[lc].to_numpy()))
                hum_logo_med = np.median(hum_logo_list, axis=0)

                cons = rdf["consensus_vcdr"].to_numpy()
                denom_mult = pair_med / hum_logo_med

                for m in MODELS:
                    m_all = calc_loa(preds[m], cons)
                    m_logo_list = []
                    for gc in gcols:
                        g = gc.replace("vcdr_", "")
                        lc = f"vcdr_logo_{g}"
                        if rdf[lc].notna().any():
                            m_logo_list.append(calc_loa(preds[m], rdf[lc].to_numpy()))
                    m_logo = np.median(m_logo_list, axis=0)
                    model_mult = m_logo / m_all
                    total_mult = model_mult * denom_mult
                    ratio_asym = m_all / pair_med
                    ratio_logo = m_logo / hum_logo_med
                    # 恒等式チェック
                    assert np.allclose(ratio_logo / ratio_asym, total_mult, rtol=1e-12)
                    rows.append({
                        "analysis": "decomposition",
                        "dataset": ds, "scope": scope, "rule": rule, "model": m,
                        "ratio_asym": ratio_asym[0], "ratio_logo": ratio_logo[0],
                        "model_all_loa": m_all[0], "model_logo_loa": m_logo[0],
                        "pair_loa": pair_med[0], "human_logo_loa": hum_logo_med[0],
                        "model_mult": model_mult[0], "model_mult_ci_low": np.percentile(model_mult[1:], 2.5), "model_mult_ci_high": np.percentile(model_mult[1:], 97.5),
                        "denom_mult": denom_mult[0], "denom_mult_ci_low": np.percentile(denom_mult[1:], 2.5), "denom_mult_ci_high": np.percentile(denom_mult[1:], 97.5),
                        "total_mult": total_mult[0], "total_mult_ci_low": np.percentile(total_mult[1:], 2.5), "total_mult_ci_high": np.percentile(total_mult[1:], 97.5),
                        "pct_change": (total_mult[0] - 1.0) * 100.0,
                    })


def run_mean_vcdr_consensus(rows: list[dict]) -> None:
    """第3の合議規則: 評価者の vCDR の算術平均。"""
    for ds, dev_list in (("chaksu", [None, "Remidio"]), ("refuge_test", [None])):
        for dev in dev_list:
            scope = dev if dev else "ALL"
            rdf, gcols, preds = load_dataset(ds, "majority", dev)
            w = make_boot_weights(rdf)
            mat = rdf[gcols].to_numpy()  # (n, G), Forus は Expert1、Bosch は Expert3 が NaN

            # 全評価者の算術平均
            cons_mean = np.nanmean(mat, axis=1)
            # 1人抜き算術平均 (列 j を除く)
            logo_means = []
            for j in range(len(gcols)):
                cols_ex = [k for k in range(len(gcols)) if k != j]
                lm = np.nanmean(mat[:, cols_ex], axis=1)
                lm[np.isnan(mat[:, j])] = np.nan
                logo_means.append(lm)

            def calc_loa(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
                mask = ~np.isnan(a_arr) & ~np.isnan(b_arr)
                if mask.all():
                    return loa_boot(a_arr - b_arr, w)
                wm = w[:, mask]
                d_m = (a_arr - b_arr)[mask]
                m_b = (wm @ d_m) / np.maximum(wm.sum(axis=1), 1)
                s_w = np.maximum(wm.sum(axis=1), 2)
                var_b = ((wm @ (d_m ** 2)) / s_w - m_b ** 2) * s_w / (s_w - 1)
                return np.abs(m_b) + 1.96 * np.sqrt(np.maximum(var_b, 0.0))

            pair_med = np.median([calc_loa(mat[:, i], mat[:, j])
                                  for i, j in itertools.combinations(range(len(gcols)), 2)
                                  if (~np.isnan(mat[:, i]) & ~np.isnan(mat[:, j])).any()], axis=0)
            hum_logo_med = np.median([calc_loa(mat[:, j], logo_means[j])
                                      for j in range(len(gcols)) if (~np.isnan(mat[:, j])).any()], axis=0)

            for m in MODELS:
                m_all = calc_loa(preds[m], cons_mean)
                m_logo = np.median([calc_loa(preds[m], logo_means[j])
                                    for j in range(len(gcols)) if (~np.isnan(mat[:, j])).any()], axis=0)
                r_asym = m_all / pair_med
                r_logo = m_logo / hum_logo_med
                pct = (r_logo / r_asym - 1.0) * 100.0
                rows.append({
                    "analysis": "mean_vcdr_models",
                    "dataset": ds, "scope": scope, "rule": "mean_vcdr", "model": m,
                    "ratio_asym": r_asym[0], "ratio_asym_ci_low": np.percentile(r_asym[1:], 2.5), "ratio_asym_ci_high": np.percentile(r_asym[1:], 97.5),
                    "ratio_logo": r_logo[0], "ratio_logo_ci_low": np.percentile(r_logo[1:], 2.5), "ratio_logo_ci_high": np.percentile(r_logo[1:], 97.5),
                    "pct_change": pct[0], "pct_ci_low": np.percentile(pct[1:], 2.5), "pct_ci_high": np.percentile(pct[1:], 97.5),
                })

            # Graders scored as models (Remidio のみ と REFUGE のみ、全員揃う場合)
            if dev == "Remidio" or ds == "refuge_test":
                G = len(gcols)
                assert not np.isnan(mat).any()
                asym_ex_list, asym_all_list, logo_list = [], [], []
                for g in range(G):
                    panel = [j for j in range(G) if j != g]
                    panel_mean = mat[:, panel].mean(axis=1)
                    pair_ex = np.median([loa_boot(mat[:, i] - mat[:, j], w) for i, j in itertools.combinations(panel, 2)], axis=0)
                    num = loa_boot(mat[:, g] - panel_mean, w)
                    asym_ex_list.append(num / pair_ex)
                    asym_all_list.append(num / pair_med)
                    # LOGO in panel
                    m_sub, h_sub = [], []
                    for h in panel:
                        rest = [x for x in panel if x != h]
                        ref_h = mat[:, rest].mean(axis=1)
                        m_sub.append(loa_boot(mat[:, g] - ref_h, w))
                        h_sub.append(loa_boot(mat[:, h] - ref_h, w))
                    logo_list.append(np.median(m_sub, axis=0) / np.median(h_sub, axis=0))
                for label, arr_list in (("asym_ex", asym_ex_list), ("asym_all", asym_all_list), ("logo", logo_list)):
                    med = np.median(arr_list, axis=0)
                    rows.append({
                        "analysis": "mean_vcdr_human_as_ai",
                        "dataset": ds, "scope": scope, "rule": "mean_vcdr", "model": label,
                        "ratio_asym": med[0], "ratio_asym_ci_low": np.percentile(med[1:], 2.5), "ratio_asym_ci_high": np.percentile(med[1:], 97.5),
                    })


def run_leave_one_rater_out_sensitivity(rows: list[dict]) -> None:
    """Chaksu Remidio (5人->4人) と REFUGE (7人->6人) で、評価者を1人ずつ除いたときの4モデル増加率の感度分析。"""
    for ds, dev, cache_name in (
        ("chaksu", "Remidio", "posthoc_subset_vcdr_chaksu_remidio.csv"),
        ("refuge_test", None, "posthoc_subset_vcdr_refuge_test.csv"),
    ):
        rdf, gcols, preds = load_dataset(ds, "majority", dev)
        ids = rdf["image_id"].tolist()
        cache_path = data_paths()["processed"] / cache_name  # posthoc_human_as_ai.py が作る
        tab = pd.read_csv(cache_path, dtype={"image_id": str}, float_precision="round_trip").set_index("image_id").loc[ids]
        G = len(gcols)

        def loa_pt(a: np.ndarray, b: np.ndarray) -> float:
            d = a - b
            return float(np.abs(np.mean(d)) + 1.96 * np.std(d, ddof=1))

        for drop in range(G):
            panel = tuple(j for j in range(G) if j != drop)
            cons_col = f"majority|{'-'.join(map(str, panel))}"
            cons_v = tab[cons_col].to_numpy()
            pair_med = float(np.median([
                loa_pt(tab[f"majority|{i}"].to_numpy(), tab[f"majority|{j}"].to_numpy())
                for i, j in itertools.combinations(panel, 2)
            ]))
            hum_logo_med = float(np.median([
                loa_pt(
                    tab[f"majority|{h}"].to_numpy(),
                    tab[f"majority|{'-'.join(map(str, (x for x in panel if x != h)))}"].to_numpy(),
                )
                for h in panel
            ]))
            for m in MODELS:
                m_all = loa_pt(preds[m], cons_v)
                m_logo = float(np.median([
                    loa_pt(
                        preds[m],
                        tab[f"majority|{'-'.join(map(str, (x for x in panel if x != h)))}"].to_numpy(),
                    )
                    for h in panel
                ]))
                r_asym = m_all / pair_med
                r_logo = m_logo / hum_logo_med
                rows.append({
                    "analysis": "leave_one_rater_out_sensitivity",
                    "dataset": ds, "scope": dev or "ALL", "rule": "majority",
                    "dropped_grader": gcols[drop].replace("vcdr_", ""),
                    "model": m,
                    "ratio_asym": r_asym, "ratio_logo": r_logo,
                    "pct_change": (r_logo / r_asym - 1.0) * 100.0,
                })


def run_refuge_per_grader_breakdown(rows: list[dict]) -> None:
    """REFUGE 7名分の個別内訳（除外前分母 vs 全ペア分母、Majority vote vs STAPLE）。"""
    for rule in ("majority", "staple"):
        rdf, gcols, _ = load_dataset("refuge_test", rule, None)

        def loa_pt(a: np.ndarray, b: np.ndarray) -> float:
            d = a - b
            return float(np.abs(np.mean(d)) + 1.96 * np.std(d, ddof=1))

        pair_all = float(np.median([
            loa_pt(rdf[a].to_numpy(), rdf[b].to_numpy())
            for a, b in itertools.combinations(gcols, 2)
        ]))
        for gc in gcols:
            g = gc.replace("vcdr_", "")
            others = [c for c in gcols if c != gc]
            pair_ex = float(np.median([
                loa_pt(rdf[a].to_numpy(), rdf[b].to_numpy())
                for a, b in itertools.combinations(others, 2)
            ]))
            num = loa_pt(rdf[gc].to_numpy(), rdf[f"vcdr_logo_{g}"].to_numpy())
            rows.append({
                "analysis": "refuge_grader_breakdown",
                "dataset": "refuge_test", "scope": "ALL", "rule": rule,
                "model": g,
                "model_all_loa": num, "pair_loa": pair_ex, "human_logo_loa": pair_all,
                "ratio_asym": num / pair_ex, "ratio_logo": num / pair_all,
                "denom_mult": pair_all / pair_ex,
            })


def main() -> None:
    rows: list[dict] = []
    run_decomposition(rows)
    run_mean_vcdr_consensus(rows)
    run_leave_one_rater_out_sensitivity(rows)
    run_refuge_per_grader_breakdown(rows)
    out = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "posthoc_ratio_decomposition.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} rows to {out_path}")

    # 結果のサマリを表示
    dec = out[out["analysis"] == "decomposition"]
    print("\n=== 1. DECOMPOSITION ===")
    print(dec[["dataset", "scope", "rule", "model", "model_mult", "denom_mult", "total_mult", "pct_change"]].to_string(index=False))

    mv = out[out["analysis"] == "mean_vcdr_models"]
    print("\n=== 2a. MEAN vCDR CONSENSUS (MODELS) ===")
    print(mv[["dataset", "scope", "model", "ratio_asym", "ratio_logo", "pct_change", "pct_ci_low", "pct_ci_high"]].to_string(index=False))

    mh = out[out["analysis"] == "mean_vcdr_human_as_ai"]
    print("\n=== 2b. MEAN vCDR CONSENSUS (HUMAN AS AI) ===")
    print(mh[["dataset", "scope", "model", "ratio_asym", "ratio_asym_ci_low", "ratio_asym_ci_high"]].to_string(index=False))

    lor = out[out["analysis"] == "leave_one_rater_out_sensitivity"]
    print("\n=== 3. LEAVE-ONE-RATER-OUT SENSITIVITY (MIN/MAX PCT CHANGE) ===")
    print(lor.groupby(["dataset", "model"])["pct_change"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
