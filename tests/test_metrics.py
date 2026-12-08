import math
import numpy as np
import pytest

from p4_metrics import (
    bland_altman,
    clean_disc_cup,
    clean_mask,
    compute_dice,
    compute_hd95,
    compute_logo_summary,
    compute_naive_ratio,
    compute_vcdr,
    enforce_cup_in_disc,
    icc_2_1,
    leave_one_out_consensus,
    majority_fusion,
    staple_fusion,
)


def _rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def test_vcdr_basic_and_edge_cases():
    disc = _rect(100, 100, 20, 70, 30, 80)  # height = 50
    cup = _rect(100, 100, 30, 55, 40, 65)   # height = 25
    assert math.isclose(compute_vcdr(disc, cup), 0.5, rel_tol=1e-6)

    # cup が空なら 0.0
    assert compute_vcdr(disc, np.zeros_like(disc)) == 0.0
    # disc も cup も空なら NaN
    assert math.isnan(compute_vcdr(np.zeros_like(disc), np.zeros_like(disc)))

    # cup が disc を少しはみ出しても cup ⊆ disc が強制され vCDR <= 1.0
    cup_big = _rect(100, 100, 15, 75, 30, 80)
    d2, c2 = enforce_cup_in_disc(disc, cup_big)
    assert np.all(d2 >= c2)
    assert compute_vcdr(disc, cup_big) <= 1.0


def test_dice_and_hd95():
    a = _rect(64, 64, 10, 30, 10, 30)
    b = _rect(64, 64, 10, 30, 10, 30)
    assert compute_dice(a, b) == 1.0
    assert compute_hd95(a, b) == 0.0

    # 2px 右にずらした矩形 -> HD95 は約 2.0
    c = _rect(64, 64, 10, 30, 12, 32)
    assert 0.85 < compute_dice(a, c) < 0.95
    assert math.isclose(compute_hd95(a, c), 2.0, abs_tol=0.1)


def test_majority_and_staple_fusion():
    gt = _rect(40, 40, 10, 30, 10, 30)
    bad = np.zeros_like(gt)
    masks = [gt, gt, gt, gt, bad]
    maj = majority_fusion(masks)
    stp = staple_fusion(masks)
    assert np.array_equal(maj, gt)
    assert np.array_equal(stp, gt)


def test_bland_altman_and_icc():
    ref = np.linspace(0.3, 0.8, 50)
    pred = ref - 0.05  # 定数バイアス -0.05, sd = 0
    ba = bland_altman(pred, ref)
    assert math.isclose(ba["bias"], -0.05, abs_tol=1e-9)
    assert math.isclose(ba["sd"], 0.0, abs_tol=1e-9)
    assert math.isclose(ba["loa_abs95"], 0.05, abs_tol=1e-9)
    assert math.isclose(ba["mae"], 0.05, abs_tol=1e-9)

    assert math.isclose(icc_2_1(ref, ref), 1.0, abs_tol=1e-9)
    assert icc_2_1(pred, ref) < 1.0  # 絶対一致なので系統バイアスで低下する


def test_logo_symmetry_and_naive_bias():
    """
    人工データで：
    1) モデルが評価者と同等のノイズ分布を持つとき、LOGO比は ≈ 1.0 になる。
    2) 従来法（モデル対全合議 ÷ 人ペア間）では、全合議がばらつきを打ち消すため
       モデルが人より有利（ratio_naive < ratio_logo）になることを再現する。
    """
    rng = np.random.default_rng(42)
    n = 400
    truth = rng.uniform(0.3, 0.8, size=n)
    sigma = 0.05
    raters = {f"R{i}": truth + rng.normal(0, sigma, size=n) for i in range(1, 6)}
    model = truth + rng.normal(0, sigma, size=n)

    all_cons = np.mean(list(raters.values()), axis=0)
    leftout = {
        g: np.mean([v for k, v in raters.items() if k != g], axis=0)
        for g in raters
    }

    logo = compute_logo_summary(model, raters, leftout)
    naive = compute_naive_ratio(model, all_cons, raters)

    assert 0.90 < logo["ratio_logo"] < 1.10
    assert naive["ratio_naive"] < logo["ratio_logo"] - 0.15


# ---------- 評価者マスクの整形（計画書 §4.1） ----------
def test_clean_mask_drops_specks_and_fills_holes():
    m = np.zeros((100, 100), dtype=bool)
    m[40:70, 40:70] = True
    m[50:55, 50:55] = False  # 穴
    m[2:4, 2:4] = True  # 焼き込みの文字のような離れた小片
    out = clean_mask(m)
    assert out[50:55, 50:55].all()
    assert not out[2:4, 2:4].any()
    # 小片があると縦径が伸びるが、整形後は本体の縦径になる
    assert compute_vcdr(m, _rect(100, 100, 45, 60, 45, 60)) < compute_vcdr(out, _rect(100, 100, 45, 60, 45, 60))
    assert np.array_equal(clean_mask(out), out)  # 2回かけても変わらない
    assert not clean_mask(np.zeros((5, 5), bool)).any()


def test_clean_mask_uses_8_connectivity():
    m = np.zeros((10, 10), dtype=bool)
    m[2, 2] = m[3, 3] = m[4, 4] = True  # 斜めにつながる3画素は1つの塊
    m[8, 0] = True
    out = clean_mask(m)
    assert out[2, 2] and out[3, 3] and out[4, 4] and not out[8, 0]


def test_clean_disc_cup_and_logo_consensus_are_cleaned():
    d = _rect(60, 60, 10, 50, 10, 50)
    c = _rect(60, 60, 20, 40, 20, 40)
    speck = np.zeros((60, 60), bool)
    speck[0, 0] = True
    cd, cc = clean_disc_cup(d | speck, c)
    assert not cd[0, 0] and cc.sum() == c.sum()
    # 3人が同じ位置に小片を描いても、投票後の合議は整形される
    loaded = {g: (d | speck, c | speck) for g in ("A", "B", "C", "D")}
    ld, lc = leave_one_out_consensus(loaded, "A")
    assert not ld[0, 0] and not lc[0, 0]
