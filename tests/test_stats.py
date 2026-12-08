import numpy as np
import pandas as pd
import pytest

from p4_stats import (
    analyze_across_models,
    analyze_h3a,
    analyze_h3b_h3c,
    analyze_h3d,
    analyze_h3e,
    apply_failure_rule,
    attach_holm,
    bootstrap_ci,
    bootstrap_indices,
    cluster_ids_from,
    cluster_inflation_table,
    confirmatory_family,
    confirmatory_h3c,
    disagreement_rate,
    failure_table,
    finalize_confirmatory,
    remidio_cluster_sensitivity,
    hard_case_ids,
    holm_bonferroni,
    merge_model,
    noninferiority_outcome,
    p_lower_above,
    p_two_sided,
    p_upper_below,
)


def test_holm_bonferroni():
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    # 昇順: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08->max=0.09, 0.20*1=0.20
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-9)

    adj_nan = holm_bonferroni([0.01, np.nan, 0.05])
    assert np.isclose(adj_nan[0], 0.02)
    assert np.isnan(adj_nan[1])
    assert np.isclose(adj_nan[2], 0.05)


def test_cluster_bootstrap_keeps_patient_eyes_together():
    # 20人 × 両眼 = 40画像
    cids = np.repeat([f"P{i:02d}" for i in range(20)], 2)
    idx_list = bootstrap_indices(len(cids), n_boot=30, seed=123, cluster_ids=cids)
    for ix in idx_list:
        assert len(ix) == 40
        # 奇数番目と偶数番目が常に同一患者ペアになっている
        assert np.all(cids[ix[0::2]] == cids[ix[1::2]])


def test_cluster_ids_mix_patient_and_image_level():
    # Chákṣu：Bosch だけ患者IDあり（CSV 読み込み後は空欄が NaN になる）
    df = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "patient_id": [np.nan, "P1", "P1", np.nan],
        }
    )
    cids = cluster_ids_from(df)
    assert list(cids) == ["img:a", "pid:P1", "pid:P1", "img:d"]
    assert cluster_ids_from(df.assign(patient_id=np.nan)) is None


def test_bootstrap_p_values_plus_one_formula():
    # 各裾は (k+1)/(B+1)。帰無側に1回も入らなくても p は 0 にならない
    boot = np.linspace(0.01, 0.10, 99)  # B = 99、すべて 0 より大きい
    assert np.isclose(p_two_sided(boot), 2 * 1 / 100)
    assert np.isclose(p_lower_above(boot, 0.0), 2 * 1 / 100)
    assert np.isclose(p_upper_below(boot, 0.0), 1.0)
    k = int(np.sum(boot >= 0.05))
    assert np.isclose(p_upper_below(boot, 0.05), min(1.0, 2 * (k + 1) / 100))
    assert np.isclose(p_two_sided(boot, 0.05), min(1.0, 2 * (min(np.sum(boot <= 0.05), k) + 1) / 100))


def test_bootstrap_p_values_agree_with_ci_away_from_boundary():
    # 境界から十分離れていれば、95% CI による判定と p < 0.05 は一致する
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 0.05, size=200)
    ci = bootstrap_ci(lambda ix: float(np.mean(x[ix])), len(x), n_boot=2000, seed=1)
    assert ci["ci_low"] > 0.0 and p_two_sided(ci["boot"]) < 0.05 and p_lower_above(ci["boot"], 0.0) < 0.05
    assert ci["ci_high"] < 0.04 and p_upper_below(ci["boot"], 0.04) < 0.05
    assert ci["ci_high"] > 0.02 and p_upper_below(ci["boot"], 0.02) >= 0.05


def test_noninferiority_three_outcomes():
    assert noninferiority_outcome(-0.02, 0.01) == "noninferior"
    assert noninferiority_outcome(0.035, 0.08) == "inferior"
    assert noninferiority_outcome(0.0, 0.05) == "inconclusive"


def test_disagreement_rate_ignores_nan_pairs():
    a = np.array([0.5, 0.65, np.nan, 0.8])
    b = np.array([0.7, 0.65, 0.9, np.nan])
    # 有効なのは最初の2組だけ：0.5<0.6 vs 0.7>=0.6 で不一致、0.65 同士で一致
    assert disagreement_rate(a, b, 0.6) == 0.5


# ---------- モデル失敗の扱い ----------
def test_failure_rule_impute_and_complete_case():
    df = pd.DataFrame(
        {
            "model": ["m1"] * 3 + ["m2"] * 3,
            "device": ["D"] * 6,
            "image_id": ["a", "b", "c"] * 2,
            "vcdr_pred": [0.5, np.nan, 0.6, 0.4, 0.5, 0.6],
        }
    )
    imp = apply_failure_rule(df, 0.42, "impute")
    assert imp.loc[1, "vcdr_pred"] == 0.42 and bool(imp.loc[1, "model_failed"])
    cc = apply_failure_rule(df, 0.42, "complete_case")
    assert sorted(cc[cc["model"] == "m1"]["image_id"]) == ["a", "c"]
    assert sorted(cc[cc["model"] == "m2"]["image_id"]) == ["a", "b", "c"]
    ft = failure_table(df)
    row = ft[(ft["model"] == "m1") & (ft["scope"] == "ALL")].iloc[0]
    assert row["n_failed"] == 1 and np.isclose(row["failure_rate"], 1 / 3)


def test_logo_refuses_unimputed_model_failure():
    from p4_metrics import compute_logo_summary

    r = {"A": np.array([0.4, 0.5, 0.6]), "B": np.array([0.45, 0.5, 0.62])}
    with pytest.raises(ValueError):
        compute_logo_summary(np.array([0.4, np.nan, 0.6]), r, {"A": r["B"], "B": r["A"]})


# ---------- H3a ----------
def _h3a_df(rng, n_img, n_ep, pred_fn, dice_fn, seeds=(1,)):
    ref = rng.uniform(0.3, 0.8, size=n_img)
    rows = []
    for s in seeds:
        for ep in range(1, n_ep + 1):
            pred = pred_fn(ref, ep)
            dice = dice_fn(ep)
            for i in range(n_img):
                rows.append(
                    {
                        "seed": s,
                        "epoch": ep,
                        "image_id": f"img_{i:03d}",
                        "patient_id": "",
                        "device": "D",
                        "dice_mean": dice[i] if np.ndim(dice) else dice,
                        "vcdr_pred": pred[i],
                        "vcdr_ref": ref[i],
                        "vcdr_logo_A": ref[i],
                        "vcdr_logo_B": ref[i],
                    }
                )
    return pd.DataFrame(rows)


def test_h3a_detects_non_surrogate_and_variance_check():
    rng = np.random.default_rng(7)
    # 10エポック：Dice は頭打ち（0.900〜0.915）だが、Dice が高いエポックほど vCDR 誤差が大きい
    df = _h3a_df(
        rng, 120, 10,
        pred_fn=lambda ref, ep: ref + rng.normal(0, 0.02 + 0.008 * ep, size=ref.size),
        dice_fn=lambda ep: 0.900 + 0.0015 * ep,
    )
    res = analyze_h3a(df, {1: 10}, n_boot=200, seed=7)["summary"].iloc[0]
    assert bool(res["variance_check_pass"]) is True
    assert res["kendall_tau"] < 0.30
    assert res["kendall_tau_ci_high"] < 0.30
    assert res["rel_loa_diff"] >= 0.15
    assert res["rel_loa_diff_ci_low"] > 0.0
    assert res["h3a_outcome"] == "not_surrogate"


def test_h3a_positive_surrogate_and_pooled_seeds():
    rng = np.random.default_rng(11)
    # Dice が高いエポックほど vCDR 誤差が小さい。e_Dice（検証で最良）= 最終エポック
    df = _h3a_df(
        rng, 150, 8,
        pred_fn=lambda ref, ep: ref + rng.normal(0, 0.10 - 0.01 * ep, size=ref.size),
        dice_fn=lambda ep: 0.900 + 0.002 * ep,
        seeds=(1, 2),
    )
    out = analyze_h3a(df, {1: 8, 2: 8}, n_boot=200, seed=3)["summary"]
    assert list(out["scope"]) == ["seed1", "seed2", "pooled"]
    for _, r in out.iterrows():
        assert r["kendall_tau_ci_low"] >= 0.5
        assert r["rel_loa_diff_ci_high"] < 0.15
        assert r["h3a_outcome"] == "surrogate"


def test_h3a_ci_brackets_point_estimate_and_is_not_degenerate():
    """
    回帰テスト：e_Dice は候補に必ず入り、その中心化した差は常に 0 になる。
    basic 法で上限を作ると上限が必ず点推定以下になっていた。上限はパーセンタイル法で点推定以上になること。
    """
    rng = np.random.default_rng(31)
    # Dice 最良のエポックだけ誤差がやや大きい（母集団の Δrel は約 0.08）。境界 0.15 の近くで小標本
    df = _h3a_df(
        rng, 60, 8,
        pred_fn=lambda ref, ep: ref + rng.normal(0, 0.054 if ep == 8 else 0.05, size=ref.size),
        dice_fn=lambda ep: 0.900 + 0.001 * ep,
        seeds=(1, 2),
    )
    out = analyze_h3a(df, {1: 8, 2: 8}, n_boot=300, seed=5)["summary"]
    for _, r in out.iterrows():
        assert r["rel_loa_diff_ci_low"] <= r["rel_loa_diff"] <= r["rel_loa_diff_ci_high"]
        # 小標本では区間が広く、上限は点推定より十分大きい
        assert r["rel_loa_diff_ci_high"] - r["rel_loa_diff"] > 0.02


def test_h3a_decision_rule_and_logo_loa():
    from p4_stats import _h3a_decision, _loa_by_epoch

    # 肯定判定は分散確認によらない。否定判定は分散確認かつ CI 下限 > 0.15（境界 0.15 に対称）。τ は使わない
    assert _h3a_decision(False, 0.05, 0.0, 0.10) == "surrogate"
    assert _h3a_decision(True, 0.30, 0.18, 0.42) == "not_surrogate"
    assert _h3a_decision(True, 0.20, 0.05, 0.30) == "inconclusive"   # CI が 0.15 を跨ぐため判定不能
    assert _h3a_decision(False, 0.30, 0.18, 0.42) == "inconclusive"
    assert _h3a_decision(True, 0.20, -0.01, 0.30) == "inconclusive"

    # LOGO LoA：評価者ごとの LoA_abs95 の中央値。評価者が見ていない画像（NaN）はその評価者から除く
    rng = np.random.default_rng(5)
    n = 200
    truth = rng.uniform(0.3, 0.8, n)
    R = np.stack([truth + rng.normal(0, s, n) for s in (0.01, 0.03, 0.05)], axis=1)
    R[:50, 2] = np.nan
    P = (truth + rng.normal(0, 0.04, n))[:, None]
    got = _loa_by_epoch(P, R, np.arange(n))[0]
    per_g = []
    for g in range(3):
        ok = np.isfinite(R[:, g])
        d = P[ok, 0] - R[ok, g]
        per_g.append(abs(d.mean()) + 1.96 * d.std(ddof=1))
    assert np.isclose(got, np.median(per_g))


def test_h3a_small_plateau_is_not_estimable():
    """
    頭打ち集合が5個未満のシードは判定不能。候補が e_Dice だけだと Δrel = 0 になり、
    下限がなければ自動的に「代替指標になる」と判定されていた（回帰テスト）。数値は記述として残す。
    """
    rng = np.random.default_rng(13)
    # seed1：Dice が急に上がり、頭打ち集合は最終2エポックだけ。seed2：全8エポックが頭打ち
    dice_by_seed = {1: lambda ep: 0.80 + (0.10 if ep >= 7 else 0.0) + 0.001 * ep,
                    2: lambda ep: 0.900 + 0.001 * ep}
    parts = []
    for s in (1, 2):
        d = _h3a_df(rng, 80, 8, pred_fn=lambda ref, ep: ref + rng.normal(0, 0.05, size=ref.size),
                    dice_fn=dice_by_seed[s], seeds=(s,))
        parts.append(d)
    # 画像ごとの参照値はシード間で同じにそろえる
    df = pd.concat(parts, ignore_index=True)
    ref_cols = ["vcdr_ref", "vcdr_logo_A", "vcdr_logo_B"]
    first = df[df["seed"] == 1].drop_duplicates("image_id").set_index("image_id")[ref_cols]
    df[ref_cols] = first.loc[df["image_id"]].to_numpy()
    out = analyze_h3a(df, {1: 8, 2: 8}, n_boot=100, seed=1)["summary"].set_index("scope")
    assert out.loc["seed1", "n_plateau_epochs"] == 2
    assert out.loc["seed1", "h3a_outcome"] == "not_estimable"
    assert not out.loc["seed1", "estimable"]
    assert np.isfinite(out.loc["seed1", "rel_loa_diff_ci_high"])
    assert out.loc["seed2", "h3a_outcome"] != "not_estimable"
    # 1シードでも下限を満たさなければ、シード平均も判定不能
    assert out.loc["pooled", "h3a_outcome"] == "not_estimable"
    assert out.loc["pooled", "n_plateau_epochs"] == 2


def test_h3a_null_false_positive_rate_is_nominal():
    """
    帰無仮説（全チェックポイントが同じ分布・強く相関）の下で、
    「代替指標にならない」と誤って判定する割合が名目水準（5%）程度以下であること。
    e_LoA の選び直しと中心化ブートストラップがないと、この割合は大きくなる。
    """
    rng = np.random.default_rng(2026)
    n_sim, decisions, rel_sig = 40, 0, 0
    for k in range(n_sim):
        n = 60
        ref = rng.uniform(0.3, 0.8, size=n)
        base = ref + rng.normal(0, 0.06, size=n)
        dice_base = rng.normal(0.90, 0.03, size=n)
        rows = []
        for ep in range(1, 9):
            pred = base + rng.normal(0, 0.04, size=n)
            dice = dice_base + rng.normal(0, 0.005, size=n)
            rows += [
                {"seed": 1, "epoch": ep, "image_id": f"i{i}", "patient_id": "", "device": "D",
                 "dice_mean": dice[i], "vcdr_pred": pred[i], "vcdr_ref": ref[i],
                 "vcdr_logo_A": ref[i], "vcdr_logo_B": ref[i]}
                for i in range(n)
            ]
        r = analyze_h3a(pd.DataFrame(rows), {1: 4}, n_boot=80, seed=k)["summary"].iloc[0]
        decisions += r["h3a_outcome"] == "not_surrogate"
        rel_sig += r["rel_loa_diff_ci_low"] > 0
    assert decisions / n_sim <= 0.10
    assert rel_sig / n_sim <= 0.10


# ---------- H3b〜H3e ----------
def _synthetic_chaksu(rng, n=150, with_oracle=True, failures=0):
    truth = rng.uniform(0.3, 0.8, size=n)
    devices = ["Remidio"] * 80 + ["Forus"] * 35 + ["Bosch"] * 35
    raters = {f"Expert{k}": truth + rng.normal(0, 0.04, size=n) for k in range(1, 6)}
    # 主解析の仕様：Forus は Expert1、Bosch は Expert3 を使わない
    bosch_mask = np.array([d == "Bosch" for d in devices])
    forus_mask = np.array([d == "Forus" for d in devices])
    raters["Expert3"] = np.where(bosch_mask, np.nan, raters["Expert3"])
    raters["Expert1"] = np.where(forus_mask, np.nan, raters["Expert1"])
    size_scale = np.where(np.array(devices) == "Bosch", 3.0, 1.0)  # 機種で画素の大きさが違う

    rater_rows = []
    logo = {}
    for i in range(n):
        vals = {k: raters[k][i] for k in raters if np.isfinite(raters[k][i])}
        row = {
            "dataset": "Chaksu",
            "device": devices[i],
            "image_id": f"C_{i:03d}",
            # Bosch の一部だけ患者IDあり（2枚ずつ同一患者）
            "patient_id": f"P{i // 2}" if devices[i] == "Bosch" else "",
            "consensus_disc_area": float(rng.normal(20000, 4000)) * size_scale[i] ** 2,
            "disc_size_norm": float(rng.normal(0.15, 0.02)),
            "consensus_vcdr": float(np.mean(list(vals.values()))),
            "rater_vcdr_sd": float(np.std(list(vals.values()), ddof=1)),
        }
        for k in raters:
            row[f"vcdr_{k}"] = raters[k][i]
            if k in vals:
                others = [v for kk, v in vals.items() if kk != k]
                row[f"vcdr_logo_{k}"] = float(np.mean(others))
                logo[(i, k)] = row[f"vcdr_logo_{k}"]
            else:
                row[f"vcdr_logo_{k}"] = np.nan
        rater_rows.append(row)
    df_rater = pd.DataFrame(rater_rows)

    pred_rows = []
    specs = [("unet_best", 0.0, 0.04), ("nnunet", 0.0, 0.035), ("retfound_frozen", 0.0, 0.05),
             ("retfound_lora", 0.0, 0.04), ("medsam2_auto", -0.08, 0.05)]
    for model, bias, sd in specs:
        pv = truth + bias + rng.normal(0, sd, size=n)
        if model == "nnunet" and failures:
            pv[:failures] = np.nan
        for i in range(n):
            pred_rows.append(
                {"dataset": "Chaksu", "device": devices[i], "image_id": f"C_{i:03d}",
                 "patient_id": df_rater.loc[i, "patient_id"], "model": model, "logo_grader": "",
                 "dice_mean": 0.9 - sd, "vcdr_pred": pv[i]}
            )
    if with_oracle:
        # オラクル枠：抜いた評価者 g ごとに C_{-g} 由来の予測
        for i in range(n):
            for k in raters:
                if (i, k) in logo:
                    pred_rows.append(
                        {"dataset": "Chaksu", "device": devices[i], "image_id": f"C_{i:03d}",
                         "patient_id": df_rater.loc[i, "patient_id"], "model": "medsam2_oracle",
                         "logo_grader": k, "dice_mean": 0.88,
                         "vcdr_pred": logo[(i, k)] - 0.10 + rng.normal(0, 0.04)}
                    )
    return pd.DataFrame(pred_rows), df_rater


def test_merge_model_per_grader_and_no_silent_drop():
    rng = np.random.default_rng(5)
    df_pred, df_rater = _synthetic_chaksu(rng, n=150)
    m = merge_model(df_pred[df_pred["model"] == "medsam2_oracle"], df_rater)
    assert "vcdr_pred__Expert1" in m.columns and "vcdr_pred" not in m.columns
    assert len(m) == 150
    # 予測の画像が評価者表に見つからなければ黙って落とさず停止する
    with pytest.raises(RuntimeError):
        merge_model(df_pred[df_pred["model"] == "nnunet"], df_rater.iloc[:10])


def test_hard_cases_within_device_quantiles():
    rng = np.random.default_rng(3)
    _, df_rater = _synthetic_chaksu(rng)
    extreme, high_sd = hard_case_ids(df_rater)
    by_dev = df_rater[df_rater["image_id"].isin(extreme)].groupby("device").size()
    # 機種ごとに下位・上位から選ばれる（画素面積の大きい Bosch に偏らない）
    assert set(by_dev.index) == {"Remidio", "Forus", "Bosch"}
    assert len(high_sd) >= 0.09 * len(df_rater)


def test_h3b_h3c_h3d_h3e_end_to_end_and_holm():
    rng = np.random.default_rng(99)
    df_pred_raw, df_rater = _synthetic_chaksu(rng, failures=3)
    df_pred = apply_failure_rule(df_pred_raw, 0.45, "impute")

    h3b, h3c, h3c_agg = analyze_h3b_h3c(df_pred, df_rater, n_boot=60, seed=99)
    # オラクル枠は全合議との従来法比較ができないため H3b に入らない
    assert set(h3b["model"]) == {"unet_best", "nnunet", "retfound_frozen", "retfound_lora", "medsam2_auto"}
    assert h3b["p_value"].between(0, 1).all()
    # 主解析は Bosch の Expert3 と Forus の Expert1 を使わないので、どちらも n_raters == 4
    assert (h3c[h3c["scope"] == "Bosch"]["n_raters"] == 4).all()
    assert (h3c[h3c["scope"] == "Forus"]["n_raters"] == 4).all()
    assert (h3c[h3c["scope"] == "Remidio"]["n_raters"] == 5).all()
    assert set(h3c["noninf_outcome_nominal"]) <= {"noninferior", "inconclusive", "inferior"}
    # 確認的判定は Remidio の行だけ
    assert len(h3c_agg) == df_pred["model"].nunique()
    assert (h3c_agg["device"] == "Remidio").all()
    remidio = h3c[h3c["scope"] == "Remidio"].set_index("model")["p_noninf"]
    assert np.allclose(h3c_agg.set_index("model")["p_noninf"].loc[remidio.index], remidio)

    h3d = analyze_h3d(df_pred, df_rater, n_boot=60, seed=99)
    metrics = set(h3d["metric"])
    assert {"hard_extreme_disc_loa", "hard_extreme_disc_mae", "hard_high_disagreement_mae",
            "threshold_disagreement_0.6", "threshold_disagreement_0.7"} <= metrics
    assert h3d["diff_point"].notna().all()

    h3e, h3e_cmp = analyze_h3e(df_pred, df_rater, n_boot=60, seed=99)
    assert len(h3e) == 2
    assert h3e["bias_lt_minus_004_nominal"].all()
    assert (h3e["noninf_outcome_nominal"] == "inferior").all()
    assert h3e["h3e_nominal"].all()
    assert "model_worse_than_human" not in h3d.columns  # 向きの判定は Holm 補正の後で付ける
    assert h3e.set_index("model")["confirmatory"].to_dict() == {"medsam2_auto": True, "medsam2_oracle": False}
    assert set(h3e_cmp["metric"]) == {"loa_model_median", "bias_model_median"}

    fam = confirmatory_family(h3b, h3c, h3c_agg, h3d, h3e)
    assert set(fam["hypothesis"]) == {"H3b", "H3c", "H3d", "H3e"}
    # 族の大きさ：H3b 4 + H3c 3（Remidio）+ H3d 3モデル×3（高不一致は探索的）+ H3e 1（自動枠）= 17
    assert len(fam) == 17
    assert "hard_high_disagreement_loa" not in set(fam["metric"])
    assert set(fam[fam["hypothesis"] == "H3c"]["metric"]) == {"noninferior_Remidio"}
    assert list(fam[fam["hypothesis"] == "H3e"]["model"]) == ["medsam2_auto"]
    assert (fam["p_holm"] >= fam["p_raw"] - 1e-12).all()

    # 確認的判定は Holm 補正後の p だけ。族の外の行（探索的指標・オラクル枠）は NaN
    c_out, d_out, e_out = finalize_confirmatory(
        attach_holm(h3c_agg, fam, "H3c"), attach_holm(h3d, fam, "H3d", by_metric=True), attach_holm(h3e, fam, "H3e")
    )
    fam_c = c_out[c_out["model"].isin(fam[fam["hypothesis"] == "H3c"]["model"])]
    assert (fam_c["noninferior_confirmed"].astype(bool) == fam_c["reject_holm"].astype(bool)).all()
    expl = d_out[d_out["metric"].isin(["hard_high_disagreement_loa", "hard_high_disagreement_mae"])]
    assert expl["model_worse_than_human"].isna().all() and expl["model_better_than_human"].isna().all()
    fam_d = d_out[d_out["p_holm"].notna()]
    worse = fam_d["reject_holm"].astype(bool) & (fam_d["diff_point"] > 0)
    assert (fam_d["model_worse_than_human"].astype(bool) == worse).all()
    assert not (fam_d["model_worse_than_human"].astype(bool) & fam_d["model_better_than_human"].astype(bool)).any()
    e = e_out.set_index("model")
    assert pd.isna(e.loc["medsam2_oracle", "h3e_confirmed"])
    assert bool(e.loc["medsam2_auto", "h3e_confirmed"]) == bool(e.loc["medsam2_auto", "reject_holm"])

    across = analyze_across_models(df_pred, df_rater)
    assert len(across) == df_pred["model"].nunique()

    # complete-case：失敗3枚を除いた共通集合で、人とモデルを比べる
    df_cc = apply_failure_rule(df_pred_raw, 0.45, "complete_case")
    _, h3c_cc, _ = analyze_h3b_h3c(df_cc, df_rater, n_boot=20, seed=1)
    assert int(h3c_cc[(h3c_cc["model"] == "nnunet") & (h3c_cc["scope"] == "ALL")]["n"].iloc[0]) == 147


def test_confirmatory_h3c_uses_remidio_only():
    h3c = pd.DataFrame(
        {
            "model": ["m"] * 4,
            "scope": ["ALL", "Remidio", "Forus", "Bosch"],
            "n": [300, 200, 50, 50],
            "loa_diff": [0.0, 0.01, -0.05, 0.2],
            "loa_diff_ci_low": [-0.01, 0.0, -0.1, 0.1],
            "loa_diff_ci_high": [0.01, 0.02, 0.0, 0.3],
            "noninf_outcome_nominal": ["noninferior", "noninferior", "noninferior", "inferior"],
            "p_noninf": [0.001, 0.01, 0.03, 0.4],
        }
    )
    conf = confirmatory_h3c(h3c)
    assert len(conf) == 1
    r = conf.iloc[0]
    assert r["device"] == "Remidio" and r["n"] == 200
    assert np.isclose(r["p_noninf"], 0.01)
    # Remidio の行がないデータ（REFUGE・PAPILA）では空
    assert confirmatory_h3c(h3c[h3c["scope"] == "ALL"]).empty


def _synthetic_papila(rng, n=150):
    """PAPILA 風：全画像に患者ID（2枚ずつ）。同じ患者の2枚目は1枚目と同じ値にして、患者内相関を最大にする。"""
    df_pred, df_rater = _synthetic_chaksu(rng, n=n, with_oracle=False)
    df_rater = df_rater.assign(dataset="PAPILA", device="PAPILA", patient_id=[f"P{i // 2}" for i in range(n)])
    num = [c for c in df_rater.columns if c.startswith("vcdr_") or c in ("consensus_vcdr", "rater_vcdr_sd")]
    for i in range(1, n, 2):
        df_rater.loc[i, num] = df_rater.loc[i - 1, num].to_numpy()
    df_pred = df_pred.assign(dataset="PAPILA", device="PAPILA")
    df_pred["patient_id"] = df_pred["image_id"].map(df_rater.set_index("image_id")["patient_id"])
    for _, g in df_pred.groupby("model"):
        idx = g.index.to_numpy()
        for j in range(1, len(idx), 2):
            df_pred.loc[idx[j], "vcdr_pred"] = df_pred.loc[idx[j - 1], "vcdr_pred"]
    return df_pred, df_rater


def test_remidio_cluster_sensitivity_widens_ci_and_redoes_holm():
    rng = np.random.default_rng(21)
    df_pred, df_rater = _synthetic_chaksu(rng, n=150, with_oracle=False)
    pap_pred, pap_rater = _synthetic_papila(np.random.default_rng(22))
    infl = cluster_inflation_table([("papila", pap_pred, pap_rater, None)], n_boot=300, seed=1)
    assert set(infl["model"]) == {"nnunet", "retfound_frozen", "retfound_lora"}
    # 患者内相関が最大のデータでは、患者単位の CI が画像単位より広い
    assert (infl["ratio"] > 1.1).all()
    assert (infl["n_clusters"] == 75).all()

    h3b, h3c, h3c_agg = analyze_h3b_h3c(df_pred, df_rater, n_boot=300, seed=1)
    h3d = analyze_h3d(df_pred, df_rater, n_boot=300, seed=1)
    h3e, _ = analyze_h3e(df_pred, df_rater, n_boot=300, seed=1)
    sens = remidio_cluster_sensitivity(df_pred, df_rater, h3b, h3c, h3c_agg, h3d, h3e, infl, n_boot=300, seed=1)
    assert set(sens["inflation"]) == {"empirical", "theoretical_sqrt2"}
    assert np.isclose(sens[sens["inflation"] == "theoretical_sqrt2"]["r"].iloc[0], np.sqrt(2))
    assert (sens["r"] >= 1.0).all()
    base = h3c_agg.set_index("model")
    for _, r in sens.iterrows():
        b = base.loc[r["model"]]
        # 区間は点推定の周りに r 倍に広がる
        assert np.isclose(r["loa_diff_ci_high"] - r["loa_diff_ci_low"],
                          r["r"] * (b["loa_diff_ci_high"] - b["loa_diff_ci_low"]), rtol=1e-6)
        if b["loa_diff"] < 0.03:
            assert r["p_noninf"] >= b["p_noninf"] - 1e-12
    # 拡大係数が 1 未満なら狭めない
    shrink = infl.assign(ratio=0.5)
    s1 = remidio_cluster_sensitivity(df_pred, df_rater, h3b, h3c, h3c_agg, h3d, h3e, shrink, n_boot=300, seed=1)
    assert np.isclose(s1[s1["inflation"] == "empirical"]["r"].iloc[0], 1.0)


def _bosch5(df_rater, rng):
    """Bosch に Expert3 欄を加えた5人版の評価者表（LOGO 合議は残り4人の平均で近似）。"""
    b = df_rater[df_rater["device"] == "Bosch"].copy()
    # 実データと同じく、5人版では主解析より画像が少ない（Expert3 欄の不備と写し）
    b = b.iloc[3:].copy()
    b["vcdr_Expert3"] = b["consensus_vcdr"] + rng.normal(0, 0.04, size=len(b))
    raters = [f"Expert{k}" for k in range(1, 6)]
    vals = b[[f"vcdr_{r}" for r in raters]].to_numpy(dtype=np.float64)
    for j, r in enumerate(raters):
        b[f"vcdr_logo_{r}"] = np.delete(vals, j, axis=1).mean(axis=1)
    return b


def test_bosch5_sensitivity_uses_five_raters():
    from p4_stats import bosch5_sensitivity

    rng = np.random.default_rng(8)
    df_pred, df_rater = _synthetic_chaksu(rng, n=150, with_oracle=False)
    out = bosch5_sensitivity(df_pred, _bosch5(df_rater, rng), n_boot=200, seed=1)
    assert set(out["model"]) == {"nnunet", "retfound_frozen", "retfound_lora"}
    assert (out["n_raters"] == 5).all() and (out["n"] == 32).all()
    assert out["ci_width_ratio_patient_to_image"].notna().all()


def test_main_writes_primary_complete_case_and_staple_outputs(tmp_path, monkeypatch):
    import json
    import sys

    import p4_stats

    rng = np.random.default_rng(1)
    df_pred, df_rater = _synthetic_chaksu(rng, n=150, failures=2)
    # 計画どおりに学習した M3b（感度分析だけ）。主解析の族と表には入らない
    orig = df_pred[df_pred["model"] == "retfound_lora"].assign(model="retfound_lora_orig")
    orig["vcdr_pred"] = orig["vcdr_pred"] + rng.normal(0, 0.03, size=len(orig))
    df_pred = pd.concat([df_pred, orig], ignore_index=True)
    for sfx in ("", "_staple", "_rawpred"):
        df_pred.to_csv(tmp_path / f"per_image_metrics_chaksu{sfx}.csv", index=False)
        df_rater.to_csv(tmp_path / f"rater_vcdr_chaksu{sfx}.csv", index=False)
    (tmp_path / "refuge_train_mean_vcdr.json").write_text(json.dumps({"mean_vcdr": 0.45}), encoding="utf-8")
    pap_pred, pap_rater = _synthetic_papila(rng)
    pap_pred.to_csv(tmp_path / "per_image_metrics_papila.csv", index=False)
    pap_rater.to_csv(tmp_path / "rater_vcdr_papila.csv", index=False)
    _bosch5(df_rater, rng).to_csv(tmp_path / "rater_vcdr_chaksu_bosch5.csv", index=False)
    _near_copy(df_rater, rng).to_csv(tmp_path / "rater_vcdr_chaksu_nearcopy.csv", index=False)
    h3a = _h3a_df(
        rng, 40, 5,
        pred_fn=lambda ref, ep: ref + rng.normal(0, 0.05, size=ref.size),
        dice_fn=lambda ep: 0.9 + 0.001 * ep,
        seeds=(11,),
    )
    h3a.loc[0, "vcdr_pred"] = np.nan  # 1エポックだけ disc が空になった画像
    for c in ("dice_disc", "dice_cup", "dice_mean", "vcdr_pred"):  # 整形しない予測の列（感度分析）
        h3a[f"{c}_raw"] = h3a[c] if c in h3a else np.nan
    h3a["vcdr_pred_raw"] = h3a["vcdr_pred"] + 0.01
    h3a.to_csv(tmp_path / "h3a_per_image_chaksu.csv", index=False)
    pd.DataFrame({"epoch": [1, 2, 3, 4, 5], "val_dice_mean": [0.8, 0.85, 0.9, 0.89, 0.88]}).to_csv(
        tmp_path / "train_log_unet_seed11.csv", index=False
    )
    monkeypatch.setattr(p4_stats, "RESULTS_DIR", tmp_path)

    for extra in ([], ["--staple"], ["--raw-pred"]):
        monkeypatch.setattr(sys, "argv", ["p4_stats.py", "--dataset", "chaksu", "--n-boot", "20", "--allow-unfrozen", *extra])
        p4_stats.main()

    for tag in ("chaksu", "chaksu_cc", "chaksu_staple", "chaksu_staple_cc", "chaksu_rawpred", "chaksu_rawpred_cc"):
        fam = pd.read_csv(tmp_path / f"confirmatory_holm_{tag}.csv")
        assert len(fam) == 17 and fam["p_holm"].notna().all()
        d = pd.read_csv(tmp_path / f"h3d_hard_and_threshold_{tag}.csv")
        assert {"p_holm", "model_worse_than_human", "model_better_than_human"} <= set(d.columns)
        assert "noninferior_confirmed" in pd.read_csv(tmp_path / f"h3c_confirmatory_{tag}.csv").columns
        assert "h3e_confirmed" in pd.read_csv(tmp_path / f"h3e_medsam2_bias_{tag}.csv").columns
        assert "retfound_lora_orig" not in set(fam["model"]) | set(d["model"])
        assert "retfound_lora_orig" not in set(pd.read_csv(tmp_path / f"h3a_across_models_{tag}.csv")["model"])
    for tag in ("chaksu", "chaksu_cc"):
        for f in ("h3b_logo_shift", "h3c_noninferiority", "h3c_confirmatory", "h3d_hard_and_threshold"):
            assert set(pd.read_csv(tmp_path / f"{f}_sensitivity_models_{tag}.csv")["model"]) == {"retfound_lora_orig"}
    assert not (tmp_path / "h3b_logo_shift_sensitivity_models_chaksu_staple.csv").exists()
    # Remidio の感度分析は主解析（補完・多数決）だけで出力する
    assert len(pd.read_csv(tmp_path / "h3c_remidio_cluster_sensitivity_chaksu.csv")) == 6
    assert set(pd.read_csv(tmp_path / "h3c_cluster_inflation_chaksu.csv")["source"]) == {"chaksu_bosch", "papila"}
    assert (pd.read_csv(tmp_path / "h3c_bosch5_sensitivity_chaksu.csv")["n_raters"] == 5).all()
    nc = pd.read_csv(tmp_path / "h3c_near_copy_sensitivity_chaksu.csv")
    assert list(nc["set"]) == ["primary", "near_copy_only", "primary_plus_near_copy"]
    for tag in ("chaksu_cc", "chaksu_staple", "chaksu_staple_cc", "chaksu_rawpred"):
        assert not (tmp_path / f"h3c_remidio_cluster_sensitivity_{tag}.csv").exists()
        assert not (tmp_path / f"h3c_bosch5_sensitivity_{tag}.csv").exists()
    s = pd.read_csv(tmp_path / "h3a_checkpoints_chaksu.csv").iloc[0]
    assert s["ep_best_dice_val"] == 3
    assert pd.read_csv(tmp_path / "h3a_checkpoints_chaksu_cc.csv").iloc[0]["n_images"] == 39
    # 整形しない予測の H3a は *_raw 列から計算し、別のファイルに出す
    raw_ep = pd.read_csv(tmp_path / "h3a_epochs_chaksu_rawpred.csv")
    assert not raw_ep.equals(pd.read_csv(tmp_path / "h3a_epochs_chaksu.csv"))
    assert not (tmp_path / "h3a_epochs_chaksu_staple.csv").exists()
    fails = pd.read_csv(tmp_path / "model_failures_chaksu.csv")
    assert int(fails[(fails["model"] == "nnunet") & (fails["scope"] == "ALL")]["n_failed"].iloc[0]) == 2


def test_precision_simulation_runs():
    from p4_precision_sim import simulate_half_widths

    res = simulate_half_widths(n=60, n_raters=4, sd=0.06, n_sims=2, n_boot=30, seed=1)
    assert 0 < res["half_width_loa_diff"] < 0.2 and 0 < res["half_width_ratio"] < 2



def test_cluster_inflation_uses_only_images_with_patient_id():
    rng = np.random.default_rng(31)
    df_pred, df_rater = _synthetic_chaksu(rng)
    bosch = df_rater["device"] == "Bosch"
    ids = df_rater.loc[bosch, "image_id"].tolist()
    df_rater2 = df_rater.copy()
    df_rater2.loc[df_rater2["image_id"].isin(ids[:15]), "patient_id"] = ""  # 患者IDのない Bosch 画像
    infl = cluster_inflation_table([("chaksu_bosch", df_pred, df_rater2, "Bosch")], n_boot=200, seed=1)
    assert not infl.empty
    assert (infl["n_images"] == len(ids) - 15).all()


def _near_copy(df_rater, rng, n=40):
    """写しの画像の評価者表：Expert5 が Expert4 の写し。"""
    b = df_rater[df_rater["device"] == "Remidio"].head(n).copy()
    b["image_id"] = [f"nc{i}" for i in range(len(b))]
    b["vcdr_Expert5"] = b["vcdr_Expert4"]
    raters = [f"Expert{k}" for k in range(1, 6)]
    vals = b[[f"vcdr_{r}" for r in raters]].to_numpy(dtype=np.float64)
    for j, r in enumerate(raters):
        b[f"vcdr_logo_{r}"] = np.median(np.delete(vals, j, axis=1), axis=1)
    return b


def test_near_copy_sensitivity_shows_smaller_human_loa():
    from p4_stats import near_copy_sensitivity

    rng = np.random.default_rng(12)
    _, df_rater = _synthetic_chaksu(rng, n=150, with_oracle=False)
    out = near_copy_sensitivity(df_rater, _near_copy(df_rater, rng), n_boot=200, seed=1).set_index("set")
    n_main = int((df_rater["device"] == "Remidio").sum())
    assert out.loc["primary", "n"] == n_main and out.loc["primary_plus_near_copy", "n"] == n_main + 40
    # 写しの組では、Expert4・Expert5 の LoA が小さく出る
    assert out.loc["near_copy_only", "loa_human_Expert5"] < out.loc["primary", "loa_human_Expert5"]
    assert (out["ci_low"] <= out["loa_human_median"]).all() and (out["loa_human_median"] <= out["ci_high"]).all()
