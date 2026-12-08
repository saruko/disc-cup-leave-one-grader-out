"""
事前固定仮説 H3a〜H3e の統計解析・ブートストラップ信頼区間（10,000回）・Holm補正。
- ブートストラップは患者IDがあれば患者単位（PAPILA 全例、Chákṣu Bosch）、なければ画像単位でリサンプリングする。
- モデル失敗（disc 空で vCDR が NaN）は、主解析では REFUGE Training-400 平均 vCDR で補完し、
  感度分析（complete-case）では失敗画像を人・モデルの双方から除く。
- 確認的判定（H3b〜H3e）は Holm 補正後の p < 0.05 だけで行う。補正なしの 95% CI とその3区分は
  名目上の推定値として報告する（列名に _nominal を付ける）。H3a は単一の主要仮説なので CI で判定する。
- ブートストラップ p 値は (k+1)/(B+1) で求め、p = 0 にならないようにする。
"""
from __future__ import annotations

import argparse
import json
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from p4_config import (
    ALPHA,
    FAILURE_RATE_FLAG,
    H3A_DICE_PLATEAU_TOL,
    H3A_LOA_REL_DIFF_THRESHOLD,
    H3A_MIN_PLATEAU_EPOCHS,
    H3B_MODELS,
    H3C_CLUSTER_INFLATION_THEORETICAL,
    H3C_CONFIRMATORY_DEVICE,
    H3C_MODELS,
    H3C_NONINF_MARGIN,
    H3D_DISAGREE_TOP_PCT,
    H3D_DISC_TAIL_PCT,
    H3D_MODELS,
    H3D_VCDR_THRESHOLDS,
    H3E_BIAS_THRESHOLD,
    H3E_CONFIRMATORY_MODEL,
    H3E_MODELS,
    N_BOOT,
    RESULTS_DIR,
    SEED,
    SENSITIVITY_MODELS,
    UNET_SEEDS,
    require_frozen_plan,
)
from p4_metrics import (
    bland_altman,
    compute_logo_summary,
    compute_naive_ratio,
    icc_2_1,
    impute_failed_vcdr,
    model_vcdr_for,
)

KEY_COLS = ["dataset", "device", "image_id"]


# ---------- ブートストラップ・p 値・多重比較 ----------
def bootstrap_indices(
    n: int,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    cluster_ids: np.ndarray | None = None,
) -> list[np.ndarray]:
    """
    画像単位または患者IDクラスタ単位のブートストラップ添字列を生成する。
    """
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        return [rng.integers(0, n, size=n) for _ in range(n_boot)]

    cids = np.asarray(cluster_ids)
    uniq = np.unique(cids)
    groups = {u: np.flatnonzero(cids == u) for u in uniq}
    out = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        out.append(np.concatenate([groups[u] for u in drawn]))
    return out


def bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    cluster_ids: np.ndarray | None = None,
) -> dict:
    """点推定・SE・パーセンタイル 95% CI と、p 値計算用の反復値（boot）を返す。"""
    full_idx = np.arange(n)
    point = float(stat_fn(full_idx))
    idx_list = bootstrap_indices(n, n_boot=n_boot, seed=seed, cluster_ids=cluster_ids)
    vals = np.array([stat_fn(ix) for ix in idx_list], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"point": point, "se": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "boot": vals}
    return {
        "point": point,
        "se": float(np.std(vals, ddof=1)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "boot": vals,
    }


def boot_tail_p(k: int | np.integer, b: int) -> float:
    """反復 b 回のうち k 回が帰無側に入ったときの片側 p 値 (k+1)/(b+1)。p = 0 を避ける。"""
    return float((k + 1) / (b + 1))


def p_two_sided(boot: np.ndarray, null: float = 0.0) -> float:
    """
    CI の反転による両側 p 値 2·min(P*(θ* ≤ null), P*(θ* ≥ null))。各裾は (k+1)/(B+1) で求める。
    95% パーセンタイル CI が null を含まないことと p < 0.05 は、+1 の分を除いて一致する。
    """
    if boot.size == 0:
        return float("nan")
    b = boot.size
    k = min(np.sum(boot <= null), np.sum(boot >= null))
    return float(min(1.0, 2.0 * boot_tail_p(k, b)))


def p_upper_below(boot: np.ndarray, bound: float) -> float:
    """
    「真値 < bound」を示す p 値 2·P*(θ* ≥ bound)。片側 α = 0.025 の検定を、両側 α = 0.05 の検定と
    同じ族で Holm 補正するため2倍する（CI 上限 < bound と p < 0.05 が、+1 の分を除いて一致）。
    """
    if boot.size == 0:
        return float("nan")
    return float(min(1.0, 2.0 * boot_tail_p(np.sum(boot >= bound), boot.size)))


def p_lower_above(boot: np.ndarray, bound: float) -> float:
    """「真値 > bound」を示す p 値 2·P*(θ* ≤ bound)（p_upper_below と同じ尺度）。"""
    if boot.size == 0:
        return float("nan")
    return float(min(1.0, 2.0 * boot_tail_p(np.sum(boot <= bound), boot.size)))


def holm_bonferroni(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Holm–Bonferroni 多重比較補正（NaN は NaN のまま保持）。"""
    p = np.asarray(pvals, dtype=np.float64)
    adj = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    m = valid.size
    if m == 0:
        return adj
    order = valid[np.argsort(p[valid])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def noninferiority_outcome(ci_low: float, ci_high: float, margin: float = H3C_NONINF_MARGIN) -> str:
    """
    LoA 差の補正なし 95% CI から名目上の3区分を返す（非劣性 / 判定不能 / 劣性）。
    確認的判定ではない（確認的判定は Holm 補正後の p。finalize_confirmatory 参照）。
    """
    if not (np.isfinite(ci_low) and np.isfinite(ci_high)):
        return "not_estimable"
    if ci_high < margin:
        return "noninferior"
    if ci_low > margin:
        return "inferior"
    return "inconclusive"


def cluster_ids_from(df: pd.DataFrame, pid_col: str = "patient_id") -> np.ndarray | None:
    """
    患者IDがある画像は患者単位、ない画像は画像単位のクラスタIDを返す。
    全画像で患者IDがなければ None（画像単位ブートストラップ）。
    """
    if pid_col not in df.columns:
        return None
    pid = df[pid_col].fillna("").astype(str).str.strip()
    if (pid == "").all():
        return None
    img = "img:" + df["image_id"].astype(str)
    return np.where(pid == "", img, "pid:" + pid).astype(str)


# ---------- モデル失敗の扱い ----------
def apply_failure_rule(
    df: pd.DataFrame,
    impute_value: float,
    mode: str,
    value_col: str = "vcdr_pred",
    group_cols: tuple[str, ...] = ("model",),
) -> pd.DataFrame:
    """
    モデル失敗（value_col が NaN）の事前規定ルール。
    - mode="impute"（主解析）：補完値 impute_value（REFUGE Training-400 平均 vCDR）で置き換える。
    - mode="complete_case"（感度分析）：グループ内で1回でも失敗した画像を除く。
      人もモデルも、残った同じ画像集合で比べることになる。
    """
    out = df.copy()
    failed = ~np.isfinite(out[value_col].to_numpy(dtype=np.float64))
    out["model_failed"] = failed
    if mode == "impute":
        out[value_col], _ = impute_failed_vcdr(out[value_col].to_numpy(dtype=np.float64), impute_value)
        return out
    if mode == "complete_case":
        keep = []
        for _, g in out.groupby(list(group_cols), sort=False):
            bad_ids = set(g.loc[g["model_failed"], "image_id"])
            keep.append(g[~g["image_id"].isin(bad_ids)])
        return pd.concat(keep, ignore_index=True) if keep else out.iloc[0:0]
    raise ValueError(f"未知の mode: {mode}")


def failure_table(df_pred: pd.DataFrame) -> pd.DataFrame:
    """
    モデル × 範囲（全体・機種別）ごとの失敗件数と失敗率（画像単位）。
    予測の整形（計画書 §4.1）で予測が変わった画像の件数も数える（列があるときだけ）。
    """
    failed = ~np.isfinite(df_pred["vcdr_pred"].to_numpy(dtype=np.float64))
    has_ch = "pred_changed_by_cleaning" in df_pred.columns
    d = df_pred.assign(_failed=failed,
                       _changed=df_pred["pred_changed_by_cleaning"].astype(bool) if has_ch else False)
    img = d.groupby(["model", "device", "image_id"], as_index=False)[["_failed", "_changed"]].any()
    rows = []
    for model, gm in img.groupby("model"):
        for scope, gs in [("ALL", gm)] + list(gm.groupby("device")):
            rows.append(
                {
                    "model": model,
                    "scope": scope,
                    "n_images": int(len(gs)),
                    "n_failed": int(gs["_failed"].sum()),
                    "failure_rate": float(gs["_failed"].mean()),
                    # 失敗率が 5% を超えたら、結果が補完に依存することを明記し complete-case との一致を確かめる
                    "failure_rate_gt_flag": bool(gs["_failed"].mean() > FAILURE_RATE_FLAG),
                    "n_pred_changed_by_cleaning": int(gs["_changed"].sum()) if has_ch else np.nan,
                }
            )
    return pd.DataFrame(rows)


def merge_model(gm: pd.DataFrame, df_rater: pd.DataFrame) -> pd.DataFrame:
    """
    1モデル分の予測を評価者表に結合する。
    評価者ごとに予測が異なるモデル（logo_grader 列が空でない）は vcdr_pred__{g} 列へ横持ちにする。
    予測側の画像がすべて評価者表にあることを確かめる（黙って落とさない）。
    """
    per_grader = "logo_grader" in gm.columns and gm["logo_grader"].fillna("").astype(str).ne("").any()
    if per_grader:
        wide = gm.pivot_table(index=KEY_COLS, columns="logo_grader", values="vcdr_pred", aggfunc="first")
        wide.columns = [f"vcdr_pred__{g}" for g in wide.columns]
        wide = wide.reset_index()
        dice = gm.groupby(KEY_COLS, as_index=False)["dice_mean"].mean() if "dice_mean" in gm else None
        pred = wide.merge(dice, on=KEY_COLS) if dice is not None else wide
    else:
        cols = KEY_COLS + ["vcdr_pred"] + (["dice_mean"] if "dice_mean" in gm.columns else [])
        pred = gm[cols]
    merged = pred.merge(df_rater, on=KEY_COLS, how="inner")
    if len(merged) != len(pred):
        raise RuntimeError(f"予測 {len(pred)} 件のうち評価者表と一致したのは {len(merged)} 件です")
    return merged


def model_vector(sub: pd.DataFrame) -> np.ndarray | dict[str, np.ndarray]:
    if "vcdr_pred" in sub.columns:
        return sub["vcdr_pred"].to_numpy(dtype=np.float64)
    return {
        c[len("vcdr_pred__"):]: sub[c].to_numpy(dtype=np.float64)
        for c in sub.columns
        if c.startswith("vcdr_pred__")
    }


def _subset_model(m_v, ix: np.ndarray):
    if isinstance(m_v, dict):
        return {k: v[ix] for k, v in m_v.items()}
    return m_v[ix]


def _extract_rater_dicts(df_merged: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rater_cols = [
        c for c in df_merged.columns
        if c.startswith("vcdr_") and not c.startswith("vcdr_logo_") and not c.startswith("vcdr_pred")
    ]
    rater_vcdrs = {}
    logo_vcdrs = {}
    for col in sorted(rater_cols):
        rname = col[len("vcdr_"):]
        arr = df_merged[col].to_numpy(dtype=np.float64)
        larr = df_merged[f"vcdr_logo_{rname}"].to_numpy(dtype=np.float64)
        # 当該サブセットで有効値が2件以上ある評価者のみ含める（Bosch で Expert3 を自動除外）
        if np.isfinite(arr).sum() >= 2 and np.isfinite(larr).sum() >= 2:
            rater_vcdrs[rname] = arr
            logo_vcdrs[rname] = larr
    return rater_vcdrs, logo_vcdrs


def _logo_fn(m_v, rater_v, logo_v, key: str) -> Callable[[np.ndarray], float]:
    def fn(ix: np.ndarray) -> float:
        rv = {k: v[ix] for k, v in rater_v.items()}
        lv = {k: v[ix] for k, v in logo_v.items()}
        return compute_logo_summary(_subset_model(m_v, ix), rv, lv)[key]

    return fn


# ---------- H3a ----------
def _loa_by_epoch(P: np.ndarray, R: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """
    (画像 × チェックポイント) の vCDR 予測 P と、(画像 × 評価者) の C_{-g} の vCDR R から、
    各チェックポイントの LOGO LoA（評価者 g ごとの LoA_abs95 の中央値）を一括計算する。
    g が評価していない画像（R が NaN）は、その g の LoA から除く（compute_logo_summary と同じ）。
    """
    Pi, Ri = P[ix], R[ix]
    loas = []
    for g in range(Ri.shape[1]):
        ok = np.isfinite(Ri[:, g])
        d = Pi[ok] - Ri[ok, g][:, None]
        loas.append(np.abs(d.mean(axis=0)) + 1.96 * d.std(axis=0, ddof=1))
    return np.median(np.stack(loas, axis=0), axis=0)


def _h3a_decision(var_pass: bool, rel: float, rel_ci_low: float, rel_ci_high: float) -> str:
    """
    τ は判定に使わない（頭打ち区間では Dice の差がほぼ雑音で τ はほぼ 0 になるため、記述のみ）。
    境界 0.15 に対して対称な判定規則とし、真値 ≤ 0.15 での誤判定（第1種過誤）を制御する：
    - surrogate：Δrel の 95% CI 上限 < 0.15。分散確認の結果によらない（LoA に差がないことは肯定の典型例）。
    - not_surrogate：分散確認を通り、Δrel の 95% CI 下限 > 0.15。
    - それ以外は inconclusive。
    """
    if rel_ci_high < H3A_LOA_REL_DIFF_THRESHOLD:
        return "surrogate"
    if var_pass and rel_ci_low > H3A_LOA_REL_DIFF_THRESHOLD:
        return "not_surrogate"
    return "inconclusive"


def _pct(vals: np.ndarray, q: tuple[float, float] = (2.5, 97.5)) -> tuple[float, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))


class _H3aSeed:
    """
    1シード分の H3a 計算。
    - 頭打ち集合 E（全データの Dice で決める）と e_Dice（Validation-400 で選んだエポック）を固定する。
    - Δ_e = LoA(e_Dice) / LoA(e) − 1（e ∈ E ∪ {e_Dice}）。Δrel = max_e Δ_e（e_LoA = argmax）。
    - ブートストラップ反復ごとに e_LoA を選び直す。最小値を選ぶことによる楽観的な偏りを CI に反映するため。
      - CI 下限：中心化した最大値 max_e (Δ*_e − Δ_e) の分布の 97.5% 点を点推定から引く（basic 法）。
      - CI 上限：選び直した Δrel* = max_e Δ*_e の分布の 97.5% 点（パーセンタイル法）。
      - e_Dice では Δ*_e − Δ_e が常に 0 なので、中心化した最大値は常に 0 以上になる。basic 法で上限を
        作ると上限が必ず点推定以下になるため、上限だけパーセンタイル法とする。最大値は上に偏るので、
        上限は「代替指標になる」の判定に対して保守的に働く。
    - 分散確認：E 内の LoA の最大−最小 R を、対応のある中心化ブートストラップ
      max_e c_e − min_e c_e（c = LoA* − LoA）の分布と比べる。
    """

    def __init__(self, P: np.ndarray, Dc: np.ndarray, R: np.ndarray, epochs: list[int], e_dice: int):
        self.P, self.Dc, self.R, self.epochs, self.e_dice = P, Dc, R, epochs, e_dice
        n = len(R)
        self.dice = Dc.mean(axis=0)
        self.loa = _loa_by_epoch(P, R, np.arange(n))
        self.plateau = np.flatnonzero(self.dice >= self.dice.max() - H3A_DICE_PLATEAU_TOL)
        self.cand = np.union1d(self.plateau, [e_dice])
        self.delta = self.loa[e_dice] / self.loa[self.cand] - 1.0
        self.rel = float(self.delta.max())
        self.e_loa = int(self.cand[np.argmax(self.delta)])
        self.range = float(self.loa[self.plateau].max() - self.loa[self.plateau].min())
        self.tau = (
            float(kendalltau(self.dice[self.plateau], -self.loa[self.plateau])[0])
            if self.plateau.size >= 2
            else float("nan")
        )

    def replicate(self, ix: np.ndarray) -> tuple[float, float, float, float]:
        """(中心化 Δrel 最大値, 中心化 LoA 範囲, tau*, 選び直した Δrel*) を返す。"""
        loa_b = _loa_by_epoch(self.P, self.R, ix)
        delta_b = loa_b[self.e_dice] / loa_b[self.cand] - 1.0
        rel_c = float(np.max(delta_b - self.delta))
        rel_b = float(np.max(delta_b))
        c = (loa_b - self.loa)[self.plateau]
        range_c = float(c.max() - c.min())
        if self.plateau.size >= 2:
            dice_b = self.Dc[ix].mean(axis=0)
            tau_b = float(kendalltau(dice_b[self.plateau], -loa_b[self.plateau])[0])
        else:
            tau_b = float("nan")
        return rel_c, range_c, tau_b, rel_b


def _h3a_row(scope: str, rel: float, rel_c: np.ndarray, rng: float, range_c: np.ndarray,
             tau: float, tau_b: np.ndarray, rel_b: np.ndarray, extra: dict, estimable: bool = True) -> dict:
    """
    estimable=False（頭打ち集合が H3A_MIN_PLATEAU_EPOCHS 未満）のときも数値は記述として残し、
    h3a_outcome だけを not_estimable にする。
    """
    # 下限は中心化した最大値による basic 法、上限は Δrel* のパーセンタイル法（_H3aSeed 参照）
    rel_lo = rel - _pct(rel_c)[1]
    rel_hi = _pct(rel_b)[1]
    tau_lo, tau_hi = _pct(tau_b)
    rc = range_c[np.isfinite(range_c)]
    p_range = boot_tail_p(np.sum(rc >= rng), rc.size) if rc.size else float("nan")
    var_pass = bool(p_range < ALPHA)
    return {
        "scope": scope,
        **extra,
        "estimable": bool(estimable),
        "loa_range": rng,
        "loa_range_p_paired": p_range,
        "variance_check_pass": var_pass,
        "kendall_tau": tau,
        "kendall_tau_ci_low": tau_lo,
        "kendall_tau_ci_high": tau_hi,
        "rel_loa_diff": rel,
        "rel_loa_diff_ci_low": rel_lo,
        "rel_loa_diff_ci_high": rel_hi,
        "h3a_outcome": _h3a_decision(var_pass, rel, rel_lo, rel_hi) if estimable else "not_estimable",
    }


def analyze_h3a(
    df_h3a: pd.DataFrame,
    e_dice_by_seed: dict[int, int],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """
    H3a（主要仮説）：U-Net チェックポイント間で Dice 順位が vCDR LoA 順位を予測するか。
    - e_Dice：Validation-400 Dice 最良（best.pt）のエポック（e_dice_by_seed）。検証データとは独立なので固定。
    - e_LoA はブートストラップ反復ごとに選び直す（_H3aSeed 参照）。
    - LoA は LOGO（C_{-g} に対する LoA_abs95 の評価者間中央値）。C_{-g} の vCDR は `vcdr_logo_{g}` 列。
    - 判定：surrogate / not_surrogate / inconclusive（_h3a_decision 参照）。τ は記述のみ。
      頭打ち集合が H3A_MIN_PLATEAU_EPOCHS 未満のシードは not_estimable とする。
    - シードごとに判定し、シード平均（pooled）でも判定する。同じリサンプル画像を全シードで共有する。
      pooled は全シードが下限を満たすときだけ判定し、1つでも満たさなければ not_estimable とする。
    df_h3a の vcdr_pred は失敗ルール適用済み（有限）であること。
    """
    if not np.all(np.isfinite(df_h3a["vcdr_pred"].to_numpy(dtype=np.float64))):
        raise ValueError("H3a の vcdr_pred に NaN があります。apply_failure_rule を先に適用してください。")
    logo_cols = sorted(c for c in df_h3a.columns if c.startswith("vcdr_logo_"))
    if len(logo_cols) < 2:
        raise ValueError("H3a には vcdr_logo_{g} 列が2つ以上必要です（LOGO の LoA を使うため）")
    seeds = sorted(int(s) for s in df_h3a["seed"].unique())
    first = df_h3a[df_h3a["seed"] == seeds[0]]
    img_ids = sorted(first["image_id"].unique())
    per_img = first.drop_duplicates("image_id").set_index("image_id").loc[img_ids].reset_index()
    ref = per_img[logo_cols].to_numpy(dtype=np.float64)
    cids = cluster_ids_from(per_img)
    n = len(img_ids)

    calc: dict[int, _H3aSeed] = {}
    ep_rows = []
    for s in seeds:
        g = df_h3a[df_h3a["seed"] == s]
        P = g.pivot(index="image_id", columns="epoch", values="vcdr_pred").loc[img_ids]
        Dc = g.pivot(index="image_id", columns="epoch", values="dice_mean").loc[img_ids]
        epochs = [int(e) for e in P.columns]
        e_dice_ep = int(e_dice_by_seed[s])
        if e_dice_ep not in epochs:
            raise ValueError(f"seed {s}: e_Dice={e_dice_ep} が H3a のエポックにありません")
        c = _H3aSeed(P.to_numpy(dtype=np.float64), Dc.to_numpy(dtype=np.float64), ref, epochs, epochs.index(e_dice_ep))
        calc[s] = c
        for k, ep in enumerate(epochs):
            ep_rows.append(
                {
                    "seed": s,
                    "epoch": ep,
                    "dice_mean": float(c.dice[k]),
                    "loa_abs95": float(c.loa[k]),
                    "in_plateau": bool(k in c.plateau),
                    "is_e_dice": k == c.e_dice,
                    "is_e_loa": k == c.e_loa,
                }
            )

    boot = {s: [] for s in seeds}
    for ix in bootstrap_indices(n, n_boot=n_boot, seed=seed, cluster_ids=cids):
        for s in seeds:
            boot[s].append(calc[s].replicate(ix))
    boot_arr = {s: np.array(v, dtype=np.float64) for s, v in boot.items()}  # (n_boot, 4)

    rows = []
    for s in seeds:
        c, b = calc[s], boot_arr[s]
        rows.append(
            _h3a_row(
                f"seed{s}", c.rel, b[:, 0], c.range, b[:, 1], c.tau, b[:, 2], b[:, 3],
                {
                    "n_images": n,
                    "n_plateau_epochs": int(c.plateau.size),
                    "ep_best_dice_val": c.epochs[c.e_dice],
                    "ep_best_loa": c.epochs[c.e_loa],
                },
                estimable=c.plateau.size >= H3A_MIN_PLATEAU_EPOCHS,
            )
        )
    if len(seeds) > 1:
        stack = np.stack([boot_arr[s] for s in seeds], axis=0)  # (n_seeds, n_boot, 4)
        min_plateau = int(min(calc[s].plateau.size for s in seeds))
        rows.append(
            _h3a_row(
                "pooled",
                float(np.mean([calc[s].rel for s in seeds])), stack[:, :, 0].mean(axis=0),
                float(np.mean([calc[s].range for s in seeds])), stack[:, :, 1].mean(axis=0),
                float(np.nanmean([calc[s].tau for s in seeds])), np.nanmean(stack[:, :, 2], axis=0),
                stack[:, :, 3].mean(axis=0),
                {"n_images": n, "n_seeds": len(seeds), "n_plateau_epochs": min_plateau},
                estimable=min_plateau >= H3A_MIN_PLATEAU_EPOCHS,
            )
        )
    return {"summary": pd.DataFrame(rows), "epoch_table": pd.DataFrame(ep_rows)}


def analyze_across_models(df_pred: pd.DataFrame, df_rater: pd.DataFrame) -> pd.DataFrame:
    """補助解析：モデル間での平均 Dice と LOGO の LoA の関係（Kendall tau、記述のみ）。"""
    rows = []
    for model, gm in df_pred.groupby("model"):
        merged = merge_model(gm, df_rater)
        rater_v, logo_v = _extract_rater_dicts(merged)
        logo = compute_logo_summary(model_vector(merged), rater_v, logo_v)
        rows.append(
            {
                "model": model,
                "n": len(merged),
                "dice_mean": float(merged["dice_mean"].mean()),
                "loa_model_median": logo["loa_model_median"],
            }
        )
    out = pd.DataFrame(rows)
    if len(out) >= 3:
        tau = float(kendalltau(out["dice_mean"], -out["loa_model_median"])[0])
    else:
        tau = float("nan")
    out["kendall_tau_dice_vs_neg_loa"] = tau
    return out


# ---------- H3b / H3c ----------
def analyze_h3b_h3c(
    df_pred: pd.DataFrame,
    df_rater: pd.DataFrame,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    H3b（従来法→LOGO の変化率）、H3c（機種別・全体 LOGO 非劣性）、H3c の確認的判定（Remidio）を算出する。
    """
    h3b_rows, h3c_rows = [], []
    for model, gm in df_pred.groupby("model"):
        merged = merge_model(gm, df_rater)
        if len(merged) < 2:
            continue

        scopes = [("ALL", merged)] + [(dev, gd) for dev, gd in merged.groupby("device")]
        for scope_name, sub in scopes:
            rater_v, logo_v = _extract_rater_dicts(sub)
            if len(rater_v) < 2:
                continue
            m_v = model_vector(sub)
            all_v = sub["consensus_vcdr"].to_numpy(dtype=np.float64)
            cids = cluster_ids_from(sub)
            n = len(sub)

            logo = compute_logo_summary(m_v, rater_v, logo_v)
            diff_ci = bootstrap_ci(_logo_fn(m_v, rater_v, logo_v, "loa_diff"), n, n_boot, seed, cluster_ids=cids)

            # 従来法（全合議との比較）は、全画像で1つの予測を持つモデルだけで計算する
            if scope_name == "ALL" and not isinstance(m_v, dict):
                naive = compute_naive_ratio(m_v, all_v, rater_v)

                def _shift_fn(ix: np.ndarray) -> float:
                    rv = {k: v[ix] for k, v in rater_v.items()}
                    lv = {k: v[ix] for k, v in logo_v.items()}
                    r_logo = compute_logo_summary(m_v[ix], rv, lv)["ratio_logo"]
                    r_naive = compute_naive_ratio(m_v[ix], all_v[ix], rv)["ratio_naive"]
                    return ((r_logo - r_naive) / r_naive) * 100.0 if r_naive > 0 else float("nan")

                shift_ci = bootstrap_ci(_shift_fn, n, n_boot, seed, cluster_ids=cids)
                h3b_rows.append(
                    {
                        "model": model,
                        "n": n,
                        "ratio_naive": naive["ratio_naive"],
                        "ratio_logo": logo["ratio_logo"],
                        "pct_change": shift_ci["point"],
                        "pct_change_ci_low": shift_ci["ci_low"],
                        "pct_change_ci_high": shift_ci["ci_high"],
                        "p_value": p_two_sided(shift_ci["boot"]),
                        "icc_2_1": icc_2_1(m_v, all_v),
                    }
                )
            h3c_rows.append(
                {
                    "model": model,
                    "scope": scope_name,
                    "n": n,
                    "n_raters": len(rater_v),
                    "loa_human_median": logo["loa_human_median"],
                    "loa_model_median": logo["loa_model_median"],
                    "loa_diff": diff_ci["point"],
                    "loa_diff_ci_low": diff_ci["ci_low"],
                    "loa_diff_ci_high": diff_ci["ci_high"],
                    "ci_half_width": 0.5 * (diff_ci["ci_high"] - diff_ci["ci_low"]),
                    "ratio_logo": logo["ratio_logo"],
                    "noninferior_003_nominal": bool(diff_ci["ci_high"] < H3C_NONINF_MARGIN),
                    "noninf_outcome_nominal": noninferiority_outcome(diff_ci["ci_low"], diff_ci["ci_high"]),
                    "p_noninf": p_upper_below(diff_ci["boot"], H3C_NONINF_MARGIN),
                }
            )
    h3b = pd.DataFrame(h3b_rows)
    h3c = pd.DataFrame(h3c_rows)
    return h3b, h3c, confirmatory_h3c(h3c)


def confirmatory_h3c(h3c: pd.DataFrame) -> pd.DataFrame:
    """
    H3c の確認的判定：Chákṣu では Remidio（H3C_CONFIRMATORY_DEVICE）の行だけで非劣性を判定する。
    Forus・Bosch は小標本のため、機種別の行（h3c）に推定値として報告するだけにする。
    Remidio の行がないデータ（REFUGE Test-400・PAPILA）は空を返す。
    """
    rows = []
    if h3c.empty:
        return pd.DataFrame(rows)
    for r in h3c[h3c["scope"] == H3C_CONFIRMATORY_DEVICE].itertuples():
        rows.append(
            {
                "model": r.model,
                "device": H3C_CONFIRMATORY_DEVICE,
                "n": r.n,
                "loa_diff": r.loa_diff,
                "loa_diff_ci_low": r.loa_diff_ci_low,
                "loa_diff_ci_high": r.loa_diff_ci_high,
                "noninf_outcome_nominal": r.noninf_outcome_nominal,
                "p_noninf": r.p_noninf,
            }
        )
    return pd.DataFrame(rows)


# ---------- H3d ----------
def hard_case_ids(df_rater: pd.DataFrame) -> tuple[set, set]:
    """
    難症例の画像ID集合。
    1. 極端な乳頭サイズ：disc 縦径 / 画像幅（disc_size_norm）の下位・上位 5% を機種ごとに求める。
    2. 高評価者間不一致：評価者間 vCDR SD の上位 10%。
    """
    extreme = set()
    for _, g in df_rater.groupby("device"):
        size = g["disc_size_norm"].to_numpy(dtype=np.float64)
        lo, hi = np.nanpercentile(size, [H3D_DISC_TAIL_PCT, 100.0 - H3D_DISC_TAIL_PCT])
        extreme |= set(g.loc[(size <= lo) | (size >= hi), "image_id"])
    rsd = df_rater["rater_vcdr_sd"].to_numpy(dtype=np.float64)
    q = np.nanpercentile(rsd, 100.0 - H3D_DISAGREE_TOP_PCT)
    high_sd = set(df_rater.loc[rsd >= q, "image_id"])
    return extreme, high_sd


def disagreement_rate(a: np.ndarray, b: np.ndarray, th: float) -> float:
    """閾値 th での2値判定の不一致率。両方の値が有限な画像だけで計算する。"""
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float("nan")
    return float(np.mean((a[ok] >= th) != (b[ok] >= th)))


def analyze_h3d(
    df_pred: pd.DataFrame,
    df_rater: pd.DataFrame,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> pd.DataFrame:
    """H3d：難症例（極端な乳頭サイズ・高評価者間不一致）での LoA 差・MAE 差、および vCDR 0.6 / 0.7 食い違い率の差。"""
    hard_area_ids, hard_sd_ids = hard_case_ids(df_rater)

    rows = []
    for model, gm in df_pred.groupby("model"):
        merged = merge_model(gm, df_rater)
        for sub_name, id_set in [("hard_extreme_disc", hard_area_ids), ("hard_high_disagreement", hard_sd_ids)]:
            sub = merged[merged["image_id"].isin(id_set)].reset_index(drop=True)
            if len(sub) < 2:
                continue
            rater_v, logo_v = _extract_rater_dicts(sub)
            if len(rater_v) < 2:
                continue
            m_v = model_vector(sub)
            cids = cluster_ids_from(sub)
            for key, label in (("loa_diff", "loa"), ("mae_diff", "mae")):
                ci = bootstrap_ci(_logo_fn(m_v, rater_v, logo_v, key), len(sub), n_boot, seed, cluster_ids=cids)
                rows.append(
                    {
                        "model": model,
                        "metric": f"{sub_name}_{label}",
                        "n": len(sub),
                        "diff_point": ci["point"],
                        "ci_low": ci["ci_low"],
                        "ci_high": ci["ci_high"],
                        "p_value": p_two_sided(ci["boot"]),
                    }
                )

        # 閾値 0.6 / 0.7 での二値食い違い率（各組とも両方の値が有限な画像だけで計算）
        rater_v, _ = _extract_rater_dicts(merged)
        m_v = model_vector(merged)
        raters = sorted(rater_v.keys())
        cids = cluster_ids_from(merged)
        for th in H3D_VCDR_THRESHOLDS:
            def _disagree_diff(ix: np.ndarray, th: float = th) -> float:
                m_rates = [disagreement_rate(model_vcdr_for(m_v, r)[ix], rater_v[r][ix], th) for r in raters]
                h_rates = [
                    disagreement_rate(rater_v[raters[i]][ix], rater_v[raters[j]][ix], th)
                    for i in range(len(raters))
                    for j in range(i + 1, len(raters))
                ]
                return float(np.nanmean(m_rates) - np.nanmean(h_rates))

            ci = bootstrap_ci(_disagree_diff, len(merged), n_boot, seed, cluster_ids=cids)
            rows.append(
                {
                    "model": model,
                    "metric": f"threshold_disagreement_{th:.1f}",
                    "n": len(merged),
                    "diff_point": ci["point"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "p_value": p_two_sided(ci["boot"]),
                }
            )
    return pd.DataFrame(rows)


# ---------- H3e ----------
def analyze_h3e(
    df_pred: pd.DataFrame,
    df_rater: pd.DataFrame,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    H3e：MedSAM2（自動枠・オラクル枠）の陥凹過小評価バイアスと LOGO での劣性。データセットの全画像で計算する。
    - バイアス：抜いた評価者ごとの mean(モデル − C_{-g}) の中央値。名目上の条件は 95% CI 上限 < −0.04。
    - LOGO LoA 差：名目上の3区分（非劣性 CI 上限 < +0.03 / 判定不能 / 劣性 CI 下限 > +0.03）。
    - H3e 成立：バイアス条件かつ劣性。p_h3e = max(p_bias, p_inf)（intersection-union）。
      確認的判定は自動枠（H3E_CONFIRMATORY_MODEL）の Holm 補正後の p だけで行う（finalize_confirmatory）。
      オラクル枠は陥凹の縦の範囲をほぼ与えるので、性能の上限として記述する（confirmatory=False）。
    2つ目の戻り値は自動枠とオラクル枠の差（対応のあるブートストラップ）。
    """
    rows = []
    merged_by_model = {}
    for model in H3E_MODELS:
        gm = df_pred[df_pred["model"] == model]
        if gm.empty:
            continue
        merged = merge_model(gm, df_rater)
        merged_by_model[model] = merged
        rater_v, logo_v = _extract_rater_dicts(merged)
        m_v = model_vector(merged)
        cids = cluster_ids_from(merged)
        n = len(merged)

        bias_ci = bootstrap_ci(_logo_fn(m_v, rater_v, logo_v, "bias_model_median"), n, n_boot, seed, cluster_ids=cids)
        diff_ci = bootstrap_ci(_logo_fn(m_v, rater_v, logo_v, "loa_diff"), n, n_boot, seed, cluster_ids=cids)
        bias_ok = bool(bias_ci["ci_high"] < H3E_BIAS_THRESHOLD)
        outcome = noninferiority_outcome(diff_ci["ci_low"], diff_ci["ci_high"])
        p_bias = p_upper_below(bias_ci["boot"], H3E_BIAS_THRESHOLD)
        p_inf = p_lower_above(diff_ci["boot"], H3C_NONINF_MARGIN)
        rows.append(
            {
                "model": model,
                "confirmatory": model == H3E_CONFIRMATORY_MODEL,
                "n": n,
                "bias": bias_ci["point"],
                "bias_ci_low": bias_ci["ci_low"],
                "bias_ci_high": bias_ci["ci_high"],
                "bias_lt_minus_004_nominal": bias_ok,
                "p_bias": p_bias,
                "logo_loa_diff": diff_ci["point"],
                "logo_loa_diff_ci_low": diff_ci["ci_low"],
                "logo_loa_diff_ci_high": diff_ci["ci_high"],
                "noninf_outcome_nominal": outcome,
                "p_inferior": p_inf,
                "h3e_nominal": bool(bias_ok and outcome == "inferior"),
                # 2条件の同時成立（intersection-union）の p 値は2つの p 値の大きいほう
                "p_h3e": float(max(p_bias, p_inf)),
            }
        )

    cmp_rows = []
    if set(H3E_MODELS) <= set(merged_by_model):
        a, o = (merged_by_model[m] for m in H3E_MODELS)
        common = sorted(set(a["image_id"]) & set(o["image_id"]))
        a = a.set_index("image_id").loc[common].reset_index()
        o = o.set_index("image_id").loc[common].reset_index()
        rater_v, logo_v = _extract_rater_dicts(a)
        va, vo = model_vector(a), model_vector(o)
        cids = cluster_ids_from(a)
        for key in ("loa_model_median", "bias_model_median"):
            fa = _logo_fn(va, rater_v, logo_v, key)
            fo = _logo_fn(vo, rater_v, logo_v, key)
            ci = bootstrap_ci(lambda ix: fa(ix) - fo(ix), len(common), n_boot, seed, cluster_ids=cids)
            cmp_rows.append(
                {
                    "comparison": f"{H3E_MODELS[0]}_minus_{H3E_MODELS[1]}",
                    "metric": key,
                    "n": len(common),
                    "diff_point": ci["point"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "p_value": p_two_sided(ci["boot"]),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(cmp_rows)


# ---------- 確認的検定の族と Holm 補正 ----------
# 高評価者間不一致（hard_high_disagreement_loa）は平均への回帰でモデル有利に偏るため確認的族に含めず探索的解析とする
H3D_FAMILY_METRICS = (
    "hard_extreme_disc_loa",
    *[f"threshold_disagreement_{th:.1f}" for th in H3D_VCDR_THRESHOLDS],
)


def confirmatory_family(
    h3b: pd.DataFrame,
    h3c: pd.DataFrame,
    h3c_agg: pd.DataFrame,
    h3d: pd.DataFrame,
    h3e: pd.DataFrame,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """
    確認的検定の族（H3b〜H3e の主判定）を集め、Holm 補正後の p 値を付ける。
    H3c は Remidio の行があるデータ（Chákṣu）では Remidio の非劣性、そうでなければ全体（ALL）の非劣性を使う。
    H3e は自動枠だけを族に入れる。
    """
    fam = []
    for r in h3b.itertuples() if not h3b.empty else []:
        if r.model in H3B_MODELS:
            fam.append(("H3b", r.model, "pct_change_ne_0", r.p_value))
    if not h3c_agg.empty:
        for r in h3c_agg.itertuples():
            if r.model in H3C_MODELS:
                fam.append(("H3c", r.model, f"noninferior_{H3C_CONFIRMATORY_DEVICE}", r.p_noninf))
    elif not h3c.empty:
        for r in h3c[h3c["scope"] == "ALL"].itertuples():
            if r.model in H3C_MODELS:
                fam.append(("H3c", r.model, "noninferior_all", r.p_noninf))
    for r in h3d.itertuples() if not h3d.empty else []:
        if r.model in H3D_MODELS and r.metric in H3D_FAMILY_METRICS:
            fam.append(("H3d", r.model, r.metric, r.p_value))
    for r in h3e.itertuples() if not h3e.empty else []:
        if r.model == H3E_CONFIRMATORY_MODEL:
            fam.append(("H3e", r.model, "bias_and_inferior", r.p_h3e))
    out = pd.DataFrame(fam, columns=["hypothesis", "model", "metric", "p_raw"])
    out["p_holm"] = holm_bonferroni(out["p_raw"].to_numpy(dtype=np.float64)) if len(out) else []
    out["reject_holm"] = out["p_holm"] < alpha
    return out


def attach_holm(df: pd.DataFrame, fam: pd.DataFrame, hypothesis: str, by_metric: bool = False) -> pd.DataFrame:
    """確認的検定の族で求めた Holm 補正後の p 値を、各結果表の該当行に付ける（族の外の行は NaN）。"""
    if df.empty:
        return df
    keys = ["model", "metric"] if by_metric else ["model"]
    f = fam[fam["hypothesis"] == hypothesis][keys + ["p_holm", "reject_holm"]]
    return df.merge(f, on=keys, how="left")


def _holm_flag(df: pd.DataFrame, extra: np.ndarray | None = None) -> pd.Series:
    """族に入る行は reject_holm（と追加条件）の真偽、族の外の行（p_holm が NaN）は NaN を返す。"""
    in_fam = df["p_holm"].notna().to_numpy()
    rej = df["reject_holm"].fillna(False).astype(bool).to_numpy()
    val = rej & (extra if extra is not None else True)
    return pd.Series(np.where(in_fam, val, np.nan), index=df.index, dtype=object)


def finalize_confirmatory(
    h3c_agg: pd.DataFrame, h3d: pd.DataFrame, h3e: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    attach_holm 後の表に、Holm 補正後の p < 0.05 による確認的判定の列を加える。
    - H3c：noninferior_confirmed = reject_holm（非劣性）。劣性は族に入らないので名目上の区分だけで示す。
    - H3d：両側検定のまま。棄却かつ点推定 > 0 を model_worse_than_human、< 0 を model_better_than_human とする。
      族の外の探索的指標（高評価者間不一致・MAE 差）は NaN。
    - H3e：h3e_confirmed = reject_holm（自動枠のみ。オラクル枠は NaN）。
    """
    if not h3c_agg.empty:
        h3c_agg = h3c_agg.assign(noninferior_confirmed=_holm_flag(h3c_agg))
    if not h3d.empty:
        d = h3d["diff_point"].to_numpy(dtype=np.float64)
        h3d = h3d.assign(
            model_worse_than_human=_holm_flag(h3d, d > 0),
            model_better_than_human=_holm_flag(h3d, d < 0),
        )
    if not h3e.empty:
        h3e = h3e.assign(h3e_confirmed=_holm_flag(h3e))
    return h3c_agg, h3d, h3e


# ---------- H3c Remidio の患者内相関の感度分析 ----------
def _loa_diff_ci(df_pred: pd.DataFrame, df_rater: pd.DataFrame, model: str, device: str | None,
                 n_boot: int, seed: int, by_cluster: bool) -> dict | None:
    """1モデル・1範囲の LoA 差（モデル − 人）のブートストラップ。by_cluster=False なら画像単位。"""
    gm = df_pred[df_pred["model"] == model]
    if gm.empty:
        return None
    sub = merge_model(gm, df_rater)
    if device is not None:
        sub = sub[sub["device"] == device].reset_index(drop=True)
    rater_v, logo_v = _extract_rater_dicts(sub)
    if len(sub) < 2 or len(rater_v) < 2:
        return None
    cids = cluster_ids_from(sub) if by_cluster else None
    ci = bootstrap_ci(_logo_fn(model_vector(sub), rater_v, logo_v, "loa_diff"), len(sub), n_boot, seed, cluster_ids=cids)
    ci["n"] = len(sub)
    ci["n_clusters"] = int(len(np.unique(cids))) if cids is not None else len(sub)
    return ci


def cluster_inflation_table(sources: list[tuple[str, pd.DataFrame, pd.DataFrame, str | None]],
                            n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """
    患者IDのあるデータ（Chákṣu Bosch・PAPILA）で、H3c の LoA 差の 95% CI 幅を
    患者単位と画像単位のブートストラップで比べ、比（患者単位 ÷ 画像単位）を求める。
    患者IDのない画像（Chákṣu Bosch の Train の ImageNNN）は1枚ずつのクラスタになり比を薄めるので、
    患者IDのある画像だけで比べる。
    sources: (名前, 予測表, 評価者表, 機種 or None) のリスト。モデルは H3C_MODELS。
    """
    rows = []
    for name, df_pred, df_rater, device in sources:
        has_pid = df_rater["patient_id"].fillna("").astype(str).str.strip() != ""
        keep = set(df_rater.loc[has_pid, "image_id"].astype(str))
        df_rater = df_rater[has_pid]
        df_pred = df_pred[df_pred["image_id"].astype(str).isin(keep)]
        for model in H3C_MODELS:
            cl = _loa_diff_ci(df_pred, df_rater, model, device, n_boot, seed, by_cluster=True)
            im = _loa_diff_ci(df_pred, df_rater, model, device, n_boot, seed, by_cluster=False)
            if cl is None or im is None:
                continue
            w_cl, w_im = cl["ci_high"] - cl["ci_low"], im["ci_high"] - im["ci_low"]
            rows.append(
                {
                    "source": name,
                    "model": model,
                    "n_images": cl["n"],
                    "n_clusters": cl["n_clusters"],
                    "ci_width_image": w_im,
                    "ci_width_patient": w_cl,
                    "ratio": w_cl / w_im if w_im > 0 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def remidio_cluster_sensitivity(
    df_pred: pd.DataFrame,
    df_rater: pd.DataFrame,
    h3b: pd.DataFrame,
    h3c: pd.DataFrame,
    h3c_agg: pd.DataFrame,
    h3d: pd.DataFrame,
    h3e: pd.DataFrame,
    inflation: pd.DataFrame,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    H3c Remidio（画像単位）の非劣性判定が、患者内相関で CI が狭く出ていた場合にも保たれるかを調べる。
    - 拡大係数 r：経験値 max(1, cluster_inflation_table の比の最大値) と、理論値 √2（全例が両眼ペアで完全相関）。
    - Remidio のブートストラップ分布を点推定の周りに r 倍に広げる（θ̃* = θ̂ + r(θ* − θ̂)）。
      CI・p_noninf を求め直し、確認的検定の族全体で Holm 補正をやり直す。
    """
    if h3c_agg.empty:
        return pd.DataFrame()
    ratios = inflation["ratio"].to_numpy(dtype=np.float64) if not inflation.empty else np.array([])
    ratios = ratios[np.isfinite(ratios)]
    r_emp = float(max(1.0, ratios.max())) if ratios.size else float("nan")
    rows = []
    for label, r in (("empirical", r_emp), ("theoretical_sqrt2", H3C_CLUSTER_INFLATION_THEORETICAL)):
        if not np.isfinite(r):
            continue
        agg = h3c_agg.copy()
        stats = {}
        for i, row in agg.iterrows():
            ci = _loa_diff_ci(df_pred, df_rater, row["model"], H3C_CONFIRMATORY_DEVICE, n_boot, seed, by_cluster=True)
            if ci is None:
                continue
            boot = ci["point"] + r * (ci["boot"] - ci["point"])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            agg.loc[i, "p_noninf"] = p_upper_below(boot, H3C_NONINF_MARGIN)
            stats[row["model"]] = (ci["point"], float(lo), float(hi))
        fam = confirmatory_family(h3b, h3c, agg, h3d, h3e)
        f = fam[fam["hypothesis"] == "H3c"].set_index("model")
        for model, (pt, lo, hi) in stats.items():
            if model not in f.index:
                continue
            rows.append(
                {
                    "inflation": label,
                    "r": r,
                    "model": model,
                    "device": H3C_CONFIRMATORY_DEVICE,
                    "loa_diff": pt,
                    "loa_diff_ci_low": lo,
                    "loa_diff_ci_high": hi,
                    "p_noninf": float(f.loc[model, "p_raw"]),
                    "p_holm": float(f.loc[model, "p_holm"]),
                    "noninferior_confirmed": bool(f.loc[model, "reject_holm"]),
                }
            )
    return pd.DataFrame(rows)


def bosch5_sensitivity(df_pred: pd.DataFrame, df_rater5: pd.DataFrame,
                       n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """
    感度分析：Chákṣu Bosch に Expert3 欄を加えた5人版で、H3c の Bosch の LoA 差と、
    患者単位と画像単位の CI 幅の比を求める。範囲はこの2つに限る（計画書 §2.2）。
    評価者が1人増えると、LOGO の残りが3人から4人になり、厳密な多数決の同数票の扱いも変わる点に注意。
    """
    pred = df_pred[(df_pred["device"] == "Bosch") & df_pred["model"].isin(H3C_MODELS)]
    # 5人版は Expert3 欄の不備と写しで 3 枚多く除く（計画書 §2.2、135 枚）。予測も同じ画像に限る
    pred = pred[pred["image_id"].isin(df_rater5["image_id"])]
    if pred.empty:
        return pd.DataFrame()
    _, h3c5, _ = analyze_h3b_h3c(pred, df_rater5, n_boot=n_boot, seed=seed)
    h3c5 = h3c5[h3c5["scope"] == "Bosch"].drop(columns=["scope"])
    infl5 = cluster_inflation_table([("chaksu_bosch5", pred, df_rater5, "Bosch")], n_boot=n_boot, seed=seed)
    out = h3c5.merge(infl5[["model", "n_clusters", "ratio"]], on="model", how="left")
    return out.rename(columns={"ratio": "ci_width_ratio_patient_to_image"})


def human_loa_median(df_rater: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """人 g と C_{-g} の LoA_abs95 の、評価者についての中央値（H3c の loa_human_median と同じ定義）と評価者別の値。"""
    rater_v, logo_v = _extract_rater_dicts(df_rater)
    per = {}
    for g in sorted(rater_v):
        ok = np.isfinite(rater_v[g]) & np.isfinite(logo_v[g])
        per[g] = bland_altman(rater_v[g][ok], logo_v[g][ok])["loa_abs95"]
    return float(np.median(list(per.values()))), per


def near_copy_sensitivity(df_rater: pd.DataFrame, df_rater_nc: pd.DataFrame,
                          device: str = H3C_CONFIRMATORY_DEVICE,
                          n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """
    感度分析：写しの基準で除いた画像を含めたとき、Remidio の人の LoA がどれだけ小さく出るかを示す（計画書 §2.2）。
    主解析の画像・写しの画像だけ・両方の3つで、人の LoA の中央値と画像単位のブートストラップ 95% CI を返す。
    モデルの予測は使わない。
    """
    main_ = df_rater[df_rater["device"] == device]
    nc = df_rater_nc[df_rater_nc["device"] == device]
    rows = []
    for name, d in (("primary", main_), ("near_copy_only", nc), ("primary_plus_near_copy", pd.concat([main_, nc]))):
        if len(d) < 2:
            continue
        d = d.reset_index(drop=True)
        point, per = human_loa_median(d)
        ci = bootstrap_ci(lambda ix, d=d: human_loa_median(d.iloc[ix])[0], len(d), n_boot, seed)
        rows.append({"set": name, "device": device, "n": len(d), "loa_human_median": point,
                     "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                     **{f"loa_human_{g}": v for g, v in per.items()}})
    return pd.DataFrame(rows)


def write_sensitivity_model_tables(df_pred: pd.DataFrame, df_rater: pd.DataFrame, tag: str, n_boot: int) -> None:
    """
    感度分析だけのモデル（計画どおりに学習した M3b など）の H3b〜H3d を、主解析と同じ関数で計算する。
    Holm 補正の族には入れない。出力は *_sensitivity_models_{tag}.csv。
    """
    h3b, h3c, h3c_agg = analyze_h3b_h3c(df_pred, df_rater, n_boot=n_boot)
    h3b.to_csv(RESULTS_DIR / f"h3b_logo_shift_sensitivity_models_{tag}.csv", index=False)
    h3c.to_csv(RESULTS_DIR / f"h3c_noninferiority_sensitivity_models_{tag}.csv", index=False)
    h3c_agg.to_csv(RESULTS_DIR / f"h3c_confirmatory_sensitivity_models_{tag}.csv", index=False)
    analyze_h3d(df_pred, df_rater, n_boot=n_boot).to_csv(
        RESULTS_DIR / f"h3d_hard_and_threshold_sensitivity_models_{tag}.csv", index=False
    )


# ---------- 実行 ----------
def read_e_dice_by_seed(seeds=UNET_SEEDS) -> dict[int, int]:
    """学習ログから e_Dice（Validation-400 の平均 Dice 最良 = best.pt のエポック）を読む。"""
    out = {}
    for s in seeds:
        log = pd.read_csv(RESULTS_DIR / f"train_log_unet_seed{s}.csv")
        out[int(s)] = int(log.loc[log["val_dice_mean"].idxmax(), "epoch"])
    return out


def read_impute_value() -> float:
    p = RESULTS_DIR / "refuge_train_mean_vcdr.json"
    if not p.exists():
        raise FileNotFoundError(f"補完値ファイルがありません（先に p4_eval.py を実行）: {p}")
    return float(json.loads(p.read_text(encoding="utf-8"))["mean_vcdr"])


def load_papila_for_inflation(impute_value: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chákṣu の Remidio 感度分析に使う PAPILA の評価結果（主解析と同じ補完）を読む。"""
    pred_p = RESULTS_DIR / "per_image_metrics_papila.csv"
    rater_p = RESULTS_DIR / "rater_vcdr_papila.csv"
    if not (pred_p.exists() and rater_p.exists()):
        raise FileNotFoundError(
            "H3c Remidio の感度分析には PAPILA の評価結果が必要です。先に `p4_eval.py --dataset papila` を実行してください: "
            f"{pred_p}"
        )
    return apply_failure_rule(pd.read_csv(pred_p), impute_value, "impute"), pd.read_csv(rater_p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="chaksu", choices=["chaksu", "refuge_test", "papila"])
    ap.add_argument("--staple", action="store_true", help="感度分析：STAPLE 融合の評価結果（*_staple.csv）を使う")
    ap.add_argument("--raw-pred", action="store_true",
                    help="感度分析：整形しない予測の評価結果（*_rawpred.csv と H3a の *_raw 列）を使う")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="ブートストラップ回数（本解析は既定の 10,000 回）")
    ap.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()

    require_frozen_plan(allow_unfrozen=args.allow_unfrozen)
    ds = args.dataset
    if args.staple and args.raw_pred:
        raise ValueError("--staple と --raw-pred は同時に指定できません")
    sfx = "_staple" if args.staple else ("_rawpred" if args.raw_pred else "")
    nb = args.n_boot
    impute_value = read_impute_value()
    # 主解析（補完）と感度分析（complete-case）
    analyses = (("impute", ""), ("complete_case", "_cc"))

    h3a_in = RESULTS_DIR / f"h3a_per_image_{ds}.csv"
    if h3a_in.exists() and not args.staple:
        df_h3a_raw = pd.read_csv(h3a_in)
        if args.raw_pred:
            # 整形しない予測の列で置き換える
            raw_cols = ["dice_disc", "dice_cup", "dice_mean", "vcdr_pred"]
            df_h3a_raw = df_h3a_raw.drop(columns=[c for c in raw_cols if c in df_h3a_raw]).rename(
                columns={f"{c}_raw": c for c in raw_cols}
            )
        e_dice = read_e_dice_by_seed(sorted(df_h3a_raw["seed"].unique()))
        for mode, cc in analyses:
            # complete-case では全シード・全エポックで1回でも失敗した画像を除く（共通の画像集合）
            df_h3a = apply_failure_rule(df_h3a_raw.assign(_all=0), impute_value, mode, group_cols=("_all",))
            res = analyze_h3a(df_h3a, e_dice, n_boot=nb)
            res["epoch_table"].to_csv(RESULTS_DIR / f"h3a_epochs_{ds}{sfx}{cc}.csv", index=False)
            res["summary"].to_csv(RESULTS_DIR / f"h3a_checkpoints_{ds}{sfx}{cc}.csv", index=False)
            print(f"[H3a {ds}{sfx}{cc}]\n", res["summary"].to_string())

    pred_in = RESULTS_DIR / f"per_image_metrics_{ds}{sfx}.csv"
    rater_in = RESULTS_DIR / f"rater_vcdr_{ds}{sfx}.csv"
    if pred_in.exists() and rater_in.exists():
        df_pred_raw = pd.read_csv(pred_in)
        df_rater = pd.read_csv(rater_in)
        if ds == "chaksu" and sfx == "":
            # 写しを含めたときの人の LoA（感度分析）。p4_eval.py --dataset chaksu が写しの画像の評価者表を書く
            nc_in = RESULTS_DIR / "rater_vcdr_chaksu_nearcopy.csv"
            if not nc_in.exists():
                raise FileNotFoundError(f"写しの画像の評価者表がありません（p4_eval.py --dataset chaksu で作る）: {nc_in}")
            near_copy_sensitivity(df_rater, pd.read_csv(nc_in), n_boot=nb).to_csv(
                RESULTS_DIR / "h3c_near_copy_sensitivity_chaksu.csv", index=False
            )
        failure_table(df_pred_raw).to_csv(RESULTS_DIR / f"model_failures_{ds}{sfx}.csv", index=False)
        # 感度分析だけのモデルは主解析の表から外し、別のファイルに出す（計画書 §9）
        is_sens = df_pred_raw["model"].isin(SENSITIVITY_MODELS)
        df_pred_sens, df_pred_raw = df_pred_raw[is_sens], df_pred_raw[~is_sens]
        for mode, cc in analyses:
            tag = f"{ds}{sfx}{cc}"
            df_pred = apply_failure_rule(df_pred_raw, impute_value, mode)
            analyze_across_models(df_pred, df_rater).to_csv(RESULTS_DIR / f"h3a_across_models_{tag}.csv", index=False)
            h3b, h3c, h3c_agg = analyze_h3b_h3c(df_pred, df_rater, n_boot=nb)
            h3d = analyze_h3d(df_pred, df_rater, n_boot=nb)
            h3e, h3e_cmp = analyze_h3e(df_pred, df_rater, n_boot=nb)
            fam = confirmatory_family(h3b, h3c, h3c_agg, h3d, h3e)
            c_out, d_out, e_out = finalize_confirmatory(
                attach_holm(h3c_agg, fam, "H3c"),
                attach_holm(h3d, fam, "H3d", by_metric=True),
                attach_holm(h3e, fam, "H3e"),
            )
            attach_holm(h3b, fam, "H3b").to_csv(RESULTS_DIR / f"h3b_logo_shift_{tag}.csv", index=False)
            h3c.to_csv(RESULTS_DIR / f"h3c_noninferiority_{tag}.csv", index=False)
            c_out.to_csv(RESULTS_DIR / f"h3c_confirmatory_{tag}.csv", index=False)
            d_out.to_csv(RESULTS_DIR / f"h3d_hard_and_threshold_{tag}.csv", index=False)
            e_out.to_csv(RESULTS_DIR / f"h3e_medsam2_bias_{tag}.csv", index=False)
            h3e_cmp.to_csv(RESULTS_DIR / f"h3e_auto_vs_oracle_{tag}.csv", index=False)
            fam.to_csv(RESULTS_DIR / f"confirmatory_holm_{tag}.csv", index=False)
            if sfx == "" and not df_pred_sens.empty:
                write_sensitivity_model_tables(apply_failure_rule(df_pred_sens, impute_value, mode), df_rater, tag, nb)

            # H3c Remidio の患者内相関の感度分析（主解析だけ。Remidio の行があるデータ＝Chákṣu）
            if mode == "impute" and sfx == "" and not h3c_agg.empty:
                pap_pred, pap_rater = load_papila_for_inflation(impute_value)
                infl = cluster_inflation_table(
                    [("chaksu_bosch", df_pred, df_rater, "Bosch"), ("papila", pap_pred, pap_rater, None)], n_boot=nb
                )
                infl.to_csv(RESULTS_DIR / f"h3c_cluster_inflation_{tag}.csv", index=False)
                remidio_cluster_sensitivity(
                    df_pred, df_rater, h3b, h3c, h3c_agg, h3d, h3e, infl, n_boot=nb
                ).to_csv(RESULTS_DIR / f"h3c_remidio_cluster_sensitivity_{tag}.csv", index=False)
                # Bosch 5人版（Expert3 欄を加える）の感度分析。p4_eval.py --dataset chaksu が評価者表を書く
                b5 = RESULTS_DIR / "rater_vcdr_chaksu_bosch5.csv"
                if not b5.exists():
                    raise FileNotFoundError(f"Bosch 5人版の評価者表がありません（p4_eval.py --dataset chaksu で作る）: {b5}")
                bosch5_sensitivity(df_pred, pd.read_csv(b5), n_boot=nb).to_csv(
                    RESULTS_DIR / f"h3c_bosch5_sensitivity_{tag}.csv", index=False
                )
            print(f"[H3b-H3e {tag}] 完了 -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
