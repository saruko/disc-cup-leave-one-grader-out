"""
共通評価指標・vCDR 計算・マスク融合（多数決 / STAPLE）・Leave-One-Grader-Out（LOGO）計算。
全モデル・全評価者・全合議マスクに対して完全に同一の compute_vcdr を適用する。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, label

# 連結成分は8近傍で数える（斜めにつながる画素も同じ塊とする）
_CONN8 = np.ones((3, 3), dtype=bool)


def enforce_cup_in_disc(disc: np.ndarray, cup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2値マスク化し、cup ⊆ disc（disc = disc | cup）を保証する。"""
    d = np.asarray(disc, dtype=bool)
    c = np.asarray(cup, dtype=bool)
    if d.shape != c.shape:
        raise ValueError(f"disc と cup の形状が不一致: {d.shape} vs {c.shape}")
    return (d | c), c


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """
    評価者マスクと合議マスクの整形（計画書 §4.1）：穴を埋め、8近傍で最大の連結成分だけを残す。
    焼き込まれた文字などの離れた小片で縦径が伸びるのを防ぐ。空のマスクは空のまま返す。
    """
    m = binary_fill_holes(np.asarray(mask, dtype=bool))
    lab, n = label(m, structure=_CONN8)
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return lab == int(sizes.argmax()) + 1


def clean_disc_cup(disc: np.ndarray, cup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """disc・cup をそれぞれ整形してから cup ⊆ disc を保証する。"""
    return enforce_cup_in_disc(clean_mask(disc), clean_mask(cup))


def compute_vcdr(disc: np.ndarray, cup: np.ndarray) -> float:
    """
    垂直 C/D 比（vCDR）を計算する共通関数。
    disc が空なら NaN、cup が空なら 0.0 を返す。
    """
    d, c = enforce_cup_in_disc(disc, cup)
    disc_rows = np.flatnonzero(d.any(axis=1))
    if disc_rows.size == 0:
        return float("nan")
    disc_h = float(disc_rows[-1] - disc_rows[0] + 1)

    cup_rows = np.flatnonzero(c.any(axis=1))
    if cup_rows.size == 0:
        return 0.0
    cup_h = float(cup_rows[-1] - cup_rows[0] + 1)
    return cup_h / disc_h


def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """2値マスク間の Dice 係数。両方空なら 1.0、片方のみ空なら 0.0。"""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    if p.shape != t.shape:
        raise ValueError(f"形状不一致: {p.shape} vs {t.shape}")
    denom = int(p.sum()) + int(t.sum())
    if denom == 0:
        return 1.0
    inter = int(np.logical_and(p, t).sum())
    return (2.0 * inter) / denom


def compute_hd95(pred: np.ndarray, target: np.ndarray) -> float:
    """2値マスク間の 95 パーセンタイル Hausdorff 距離（ピクセル単位）。"""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    if p.shape != t.shape:
        raise ValueError(f"形状不一致: {p.shape} vs {t.shape}")
    p_any, t_any = bool(p.any()), bool(t.any())
    if not p_any and not t_any:
        return 0.0
    if not p_any or not t_any:
        return float("nan")

    # 表面（境界）ピクセルを抽出
    p_surf = p ^ binary_erosion(p, border_value=0)
    t_surf = t ^ binary_erosion(t, border_value=0)
    if not p_surf.any():
        p_surf = p
    if not t_surf.any():
        t_surf = t

    dt_t = distance_transform_edt(~t_surf)
    dt_p = distance_transform_edt(~p_surf)
    dists = np.concatenate([dt_t[p_surf], dt_p[t_surf]])
    return float(np.percentile(dists, 95))


def majority_fusion(masks: list[np.ndarray]) -> np.ndarray:
    """ピクセル単位の厳密な多数決融合（票数 > N/2）。同数票は背景とする。"""
    if not masks:
        raise ValueError("masks が空です")
    stack = np.stack([np.asarray(m, dtype=np.uint8) > 0 for m in masks], axis=0)
    return 2 * stack.sum(axis=0) > len(masks)


def leave_one_out_consensus(
    loaded: dict[str, tuple[np.ndarray, np.ndarray]],
    leftout: str,
    fuse_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    評価者 leftout を除いた合議 C_{-g}（disc, cup）を返す。投票後に clean_disc_cup で整形する。
    残りが1人ならその評価者のマスクを使う（PAPILA）。
    人の比較・モデルの比較・オラクル枠の作成はすべてこの関数の出力を共有する。
    """
    if fuse_fn is None:
        fuse_fn = majority_fusion
    if leftout not in loaded:
        raise KeyError(f"評価者 {leftout} のマスクがありません")
    others = [r for r in sorted(loaded) if r != leftout]
    if not others:
        raise ValueError("C_{-g} を作るには評価者が2人以上必要です")
    if len(others) == 1:
        return clean_disc_cup(*loaded[others[0]])
    d = fuse_fn([loaded[o][0] for o in others])
    c = fuse_fn([loaded[o][1] for o in others])
    return clean_disc_cup(d, c)


def vertical_extent(mask: np.ndarray) -> float:
    """2値マスクの縦の長さ（ピクセル）。空なら NaN。"""
    rows = np.flatnonzero(np.asarray(mask, dtype=bool).any(axis=1))
    if rows.size == 0:
        return float("nan")
    return float(rows[-1] - rows[0] + 1)


def impute_failed_vcdr(vcdr: np.ndarray, fill_value: float) -> tuple[np.ndarray, np.ndarray]:
    """
    モデルの失敗（disc が空で vCDR が NaN）を情報なしの予測値 fill_value で補完する。
    戻り値：(補完後の vCDR, 失敗フラグ)。
    """
    v = np.asarray(vcdr, dtype=np.float64)
    failed = ~np.isfinite(v)
    return np.where(failed, float(fill_value), v), failed


def staple_fusion(
    masks: list[np.ndarray],
    max_iter: int = 50,
    tol: float = 1e-5,
    prior: float | None = None,
) -> np.ndarray:
    """
    2値マスク集合に対する STAPLE（Warfield et al., IEEE TMI 2004）EM 実装。
    感度 p_j・特異度 q_j を反復推定し、事後確率 >= 0.5 を前景とする。
    """
    if not masks:
        raise ValueError("masks が空です")
    D = np.stack([np.asarray(m, dtype=np.bool_) for m in masks], axis=0)  # (R, H, W)
    R = D.shape[0]
    if R == 1:
        return D[0].copy()

    # 計算高速化のため全評価者が 0 の領域を除いた外接領域ではなくフラット配列で処理
    flat = D.reshape(R, -1)  # (R, N)
    N = flat.shape[1]
    if prior is None:
        g = float(np.clip(flat.mean(), 1e-4, 1.0 - 1e-4))
    else:
        g = float(np.clip(prior, 1e-4, 1.0 - 1e-4))

    p = np.full(R, 0.9, dtype=np.float64)
    q = np.full(R, 0.9, dtype=np.float64)
    eps = 1e-7

    W = np.empty(N, dtype=np.float64)
    for _ in range(max_iter):
        # E-step（対数空間でアンダーフロー防止）
        log_a = np.full(N, np.log(g), dtype=np.float64)
        log_b = np.full(N, np.log(1.0 - g), dtype=np.float64)
        for j in range(R):
            dj = flat[j]
            log_a += np.where(dj, np.log(p[j]), np.log(1.0 - p[j]))
            log_b += np.where(dj, np.log(1.0 - q[j]), np.log(q[j]))
        # W = a / (a + b) = 1 / (1 + exp(log_b - log_a))
        diff = np.clip(log_b - log_a, -50.0, 50.0)
        W_new = 1.0 / (1.0 + np.exp(diff))

        # M-step
        sum_W = float(W_new.sum())
        sum_1mW = float(N - sum_W)
        p_new = np.empty(R, dtype=np.float64)
        q_new = np.empty(R, dtype=np.float64)
        for j in range(R):
            dj = flat[j]
            tp = float(W_new[dj].sum())
            tn = float((1.0 - W_new[~dj]).sum())
            p_new[j] = np.clip(tp / max(sum_W, eps), eps, 1.0 - eps)
            q_new[j] = np.clip(tn / max(sum_1mW, eps), eps, 1.0 - eps)

        delta = max(float(np.abs(p_new - p).max()), float(np.abs(q_new - q).max()))
        p, q, W = p_new, q_new, W_new
        if delta < tol:
            break

    return (W >= 0.5).reshape(D.shape[1:])


def bland_altman(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """
    Bland–Altman 統計量を計算する（差 d = pred - ref）。
    主要スカラー指標 loa_abs95 = |bias| + 1.96 * sd。
    """
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(r)
    n = int(valid.sum())
    if n < 2:
        return {
            "n": n,
            "bias": float("nan"),
            "sd": float("nan"),
            "loa_low": float("nan"),
            "loa_high": float("nan"),
            "loa_half": float("nan"),
            "loa_abs95": float("nan"),
            "mae": float("nan"),
        }
    d = p[valid] - r[valid]
    bias = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    loa_half = 1.96 * sd
    loa_low = bias - loa_half
    loa_high = bias + loa_half
    loa_abs95 = abs(bias) + loa_half
    mae = float(np.mean(np.abs(d)))
    return {
        "n": n,
        "bias": bias,
        "sd": sd,
        "loa_low": loa_low,
        "loa_high": loa_high,
        "loa_half": loa_half,
        "loa_abs95": loa_abs95,
        "mae": mae,
    }


def icc_2_1(y1: np.ndarray, y2: np.ndarray) -> float:
    """
    絶対一致の二元変量効果級内相関係数 ICC(2,1)（Shrout & Fleiss 1979）。
    k = 2 評価者（例：モデルと合議）。
    """
    a = np.asarray(y1, dtype=np.float64)
    b = np.asarray(y2, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    n = int(valid.sum())
    if n < 2:
        return float("nan")
    X = np.column_stack([a[valid], b[valid]])  # (n, 2)
    k = 2
    grand_mean = X.mean()
    row_means = X.mean(axis=1)
    col_means = X.mean(axis=0)

    ss_r = k * np.sum((row_means - grand_mean) ** 2)
    ss_c = n * np.sum((col_means - grand_mean) ** 2)
    ss_t = np.sum((X - grand_mean) ** 2)
    ss_e = ss_t - ss_r - ss_c

    ms_r = ss_r / (n - 1)
    ms_c = ss_c / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e)) / n
    if denom <= 0:
        return float("nan")
    return float((ms_r - ms_e) / denom)


def _require_finite_model(v: np.ndarray) -> None:
    if not np.all(np.isfinite(v)):
        raise ValueError(
            "モデルの vCDR に NaN があります。失敗例は事前に補完するか、"
            "complete-case 解析では人とモデルの双方から除いてください。"
        )


def model_vcdr_for(model_vcdr: np.ndarray | dict[str, np.ndarray], g: str) -> np.ndarray:
    """モデルの vCDR を返す。評価者ごとに予測が異なるモデル（オラクル枠）は dict で渡す。"""
    if isinstance(model_vcdr, dict):
        return np.asarray(model_vcdr[g], dtype=np.float64)
    return np.asarray(model_vcdr, dtype=np.float64)


def compute_logo_summary(
    model_vcdr: np.ndarray | dict[str, np.ndarray],
    rater_vcdrs: dict[str, np.ndarray],
    leftout_consensus_vcdrs: dict[str, np.ndarray],
) -> dict[str, float | dict[str, float]]:
    """
    Leave-One-Grader-Out（LOGO）比較の集計。
    model_vcdr: (N,) array、または {rater_name: (N,) array}（C_{-g} 由来の枠で予測したモデル）
    rater_vcdrs: {rater_name: (N,) array}
    leftout_consensus_vcdrs: {rater_name: (N,) array}  (rater g を除いた合議 C_{-g} の vCDR)
    人 g とモデルは同じ C_{-g} と比べる。モデルの vCDR は全画像で有限でなければならない。
    """
    raters = sorted(rater_vcdrs.keys())
    if set(raters) != set(leftout_consensus_vcdrs.keys()):
        raise ValueError("rater_vcdrs と leftout_consensus_vcdrs のキーが一致しません")
    if len(raters) < 2:
        raise ValueError("LOGO には2人以上の評価者が必要です")

    human_loas: dict[str, float] = {}
    model_loas: dict[str, float] = {}
    human_maes: dict[str, float] = {}
    model_maes: dict[str, float] = {}

    biases: dict[str, float] = {}
    for g in raters:
        ref = np.asarray(leftout_consensus_vcdrs[g], dtype=np.float64)
        h = np.asarray(rater_vcdrs[g], dtype=np.float64)
        m = model_vcdr_for(model_vcdr, g)
        # 人 g が評価した画像（C_{-g} も有効）にモデルもそろえる
        common = np.isfinite(h) & np.isfinite(ref)
        _require_finite_model(m[common])
        ba_h = bland_altman(h[common], ref[common])
        ba_m = bland_altman(m[common], ref[common])
        biases[g] = ba_m["bias"]
        human_loas[g] = ba_h["loa_abs95"]
        model_loas[g] = ba_m["loa_abs95"]
        human_maes[g] = ba_h["mae"]
        model_maes[g] = ba_m["mae"]

    med_h = float(np.median(list(human_loas.values())))
    med_m = float(np.median(list(model_loas.values())))
    ratio = med_m / med_h if med_h > 0 else float("nan")
    mae_h = float(np.median(list(human_maes.values())))
    mae_m = float(np.median(list(model_maes.values())))

    return {
        "loa_human_median": med_h,
        "loa_model_median": med_m,
        "loa_diff": med_m - med_h,
        "ratio_logo": ratio,
        "mae_human_median": mae_h,
        "mae_model_median": mae_m,
        "mae_diff": mae_m - mae_h,
        "bias_model_median": float(np.median(list(biases.values()))),
        "per_rater_human_loa": human_loas,
        "per_rater_model_loa": model_loas,
    }


def compute_naive_ratio(
    model_vcdr: np.ndarray,
    all_consensus_vcdr: np.ndarray,
    rater_vcdrs: dict[str, np.ndarray],
) -> dict[str, float]:
    """
    従来の評価作法（モデル対全評価者合議 vs 評価者ペア間の中央値）の誤差比を計算する（H3b用）。
    """
    _require_finite_model(np.asarray(model_vcdr, dtype=np.float64))
    ba_m = bland_altman(model_vcdr, all_consensus_vcdr)
    raters = sorted(rater_vcdrs.keys())
    pair_loas = []
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            ba_p = bland_altman(rater_vcdrs[raters[i]], rater_vcdrs[raters[j]])
            pair_loas.append(ba_p["loa_abs95"])
    med_pair = float(np.median(pair_loas))
    ratio = ba_m["loa_abs95"] / med_pair if med_pair > 0 else float("nan")
    return {
        "loa_model_vs_all": ba_m["loa_abs95"],
        "loa_human_pairwise_median": med_pair,
        "ratio_naive": ratio,
    }
