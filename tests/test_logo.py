"""LOGO（評価者を1人ずつ除く比較）の基準作成と、人・モデルが同じ C_{-g} を使うことの検証。"""
from pathlib import Path

import numpy as np
import pytest

from p4_data import SampleRecord
from p4_eval import pred_metrics, rater_row_for_record
from p4_metrics import (
    compute_hd95,
    compute_logo_summary,
    compute_vcdr,
    leave_one_out_consensus,
    majority_fusion,
    staple_fusion,
)
from p4_models import bbox_from_mask
from p4_predict import check_prediction_files, oracle_boxes


def _votes(n_fg: int, n_total: int) -> list[np.ndarray]:
    """1画素だけのマスクを n_total 枚作り、そのうち n_fg 枚を前景にする。"""
    return [np.array([[k < n_fg]]) for k in range(n_total)]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_majority_is_strict_and_ties_are_background(n):
    for k in range(n + 1):
        fused = bool(majority_fusion(_votes(k, n))[0, 0])
        assert fused == (2 * k > n), (n, k)
    if n % 2 == 0:
        # 同数票（N/2 対 N/2）は背景
        assert not majority_fusion(_votes(n // 2, n))[0, 0]


def _rect(y0, y1, x0, x1, shape=(60, 60)):
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _five_graders():
    # 評価者ごとに disc / cup の縦の範囲を少しずつ変える
    return {
        f"G{k}": (_rect(10, 50 + k, 10, 50), _rect(20, 30 + 2 * k, 20, 40))
        for k in range(1, 6)
    }


def test_leave_one_out_consensus_excludes_left_out_grader():
    loaded = _five_graders()
    for g in loaded:
        d, c = leave_one_out_consensus(loaded, g)
        others = [o for o in sorted(loaded) if o != g]
        exp_d = majority_fusion([loaded[o][0] for o in others])
        exp_c = majority_fusion([loaded[o][1] for o in others])
        assert np.array_equal(d, exp_d | exp_c)
        assert np.array_equal(c, exp_c)
    # g の輪郭だけを極端に変えても C_{-g} は変わらない
    changed = dict(loaded)
    changed["G1"] = (_rect(0, 60, 0, 60), _rect(0, 60, 0, 60))
    for a, b in zip(leave_one_out_consensus(loaded, "G1"), leave_one_out_consensus(changed, "G1")):
        assert np.array_equal(a, b)


def test_leave_one_out_with_two_graders_uses_the_other():
    loaded = {"Exp1": (_rect(10, 40, 10, 40), _rect(15, 25, 15, 25)),
              "Exp2": (_rect(12, 44, 10, 40), _rect(15, 30, 15, 25))}
    d, c = leave_one_out_consensus(loaded, "Exp1")
    assert np.array_equal(d, loaded["Exp2"][0]) and np.array_equal(c, loaded["Exp2"][1])
    with pytest.raises(ValueError):
        leave_one_out_consensus({"Exp1": loaded["Exp1"]}, "Exp1")


def test_staple_loo_runs_and_matches_majority_on_clean_data():
    loaded = {f"G{k}": (_rect(10, 50, 10, 50), _rect(20, 35, 20, 40)) for k in range(1, 5)}
    for g in loaded:
        a = leave_one_out_consensus(loaded, g, majority_fusion)
        b = leave_one_out_consensus(loaded, g, staple_fusion)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_human_model_and_oracle_share_the_same_c_minus_g():
    loaded = _five_graders()
    rec = SampleRecord(
        dataset="Chaksu", split="Train", image_id="Train_Remidio_X", patient_id=None, device="Remidio",
        image_path=Path("x.png"), consensus_disc_path=None, consensus_cup_path=None,
        rater_masks={g: (Path("d"), Path("c")) for g in loaded},
    )
    row, _, logo = rater_row_for_record(rec, loaded, majority_fusion, sorted(loaded))
    boxes = oracle_boxes(loaded)
    for g in loaded:
        ref = leave_one_out_consensus(loaded, g)
        # 人 g の比較基準
        assert row[f"vcdr_logo_{g}"] == compute_vcdr(*ref)
        # モデル評価（p4_eval）に渡す C_{-g}
        assert np.array_equal(logo[g][0], ref[0]) and np.array_equal(logo[g][1], ref[1])
        # オラクル枠（p4_predict）も同じ C_{-g} から作る
        assert np.array_equal(boxes[g][0], bbox_from_mask(ref[0], pad_frac=0.05))
        assert np.array_equal(boxes[g][1], bbox_from_mask(ref[1], pad_frac=0.05))
    assert row["n_raters"] == 5
    assert np.isclose(row["disc_size_norm"], row["consensus_disc_height"] / 60)


def test_logo_ratio_is_one_when_model_copies_each_left_out_grader():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.3, 0.8, 200)
    raters = {f"R{k}": truth + rng.normal(0, 0.05, 200) for k in range(5)}
    leftout = {g: np.mean([v for k, v in raters.items() if k != g], axis=0) for g in raters}
    # 評価者ごとに異なる予測（dict）：モデル = 抜いた評価者そのもの -> 人と完全に同じ LoA
    res = compute_logo_summary(dict(raters), raters, leftout)
    assert res["ratio_logo"] == pytest.approx(1.0)
    assert res["loa_diff"] == pytest.approx(0.0)
    assert res["mae_diff"] == pytest.approx(0.0)


def test_pred_metrics_hd95_normalized_by_reference_disc_height():
    td, tc = _rect(10, 50, 10, 50), _rect(20, 30, 20, 40)
    pd_, pc = _rect(10, 50, 12, 52), _rect(20, 30, 20, 40)
    m = pred_metrics(pd_, pc, td, tc)
    assert m["hd95_disc_norm"] == pytest.approx(compute_hd95(pd_ | pc, td) / 40.0)
    assert not m["model_failed"]
    empty = pred_metrics(np.zeros_like(td), np.zeros_like(tc), td, tc)
    assert empty["model_failed"] and np.isnan(empty["vcdr_pred"])


def test_missing_prediction_files_raise(tmp_path):
    rec = SampleRecord("Chaksu", "Train", "a", None, "Remidio", Path("x"), None, None, {"G1": (Path(), Path())})
    (tmp_path / "a_disc.png").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        check_prediction_files(tmp_path, [rec])
    (tmp_path / "a_cup.png").write_bytes(b"x")
    check_prediction_files(tmp_path, [rec])
    with pytest.raises(FileNotFoundError):
        check_prediction_files(tmp_path, [rec], per_grader=True)


def test_evaluate_dataset_streams_per_image_and_keeps_row_order(tmp_path, monkeypatch):
    """評価を画像ごとに行う形に変えても、出力の行と並び（モデル順 → 画像順）が変わらないこと。"""
    import pandas as pd
    from PIL import Image

    import p4_eval
    from p4_data import SampleRecord

    disc = np.zeros((40, 40), dtype=np.uint8)
    disc[8:32, 8:32] = 255
    cup = np.zeros((40, 40), dtype=np.uint8)
    cup[14:26, 14:26] = 255
    mdir = tmp_path / "masks"
    mdir.mkdir()
    recs = []
    for i in range(3):
        iid = f"img{i}"
        rm = {}
        for g in ("A", "B"):
            dp, cp = mdir / f"{iid}_{g}_disc.png", mdir / f"{iid}_{g}_cup.png"
            Image.fromarray(disc).save(dp)
            Image.fromarray(cup).save(cp)
            rm[g] = (dp, cp)
        recs.append(SampleRecord(dataset="chaksu", split="Test", image_id=iid, patient_id=f"p{i}", device="D",
                                 image_path=mdir / f"{iid}.png", consensus_disc_path=None, consensus_cup_path=None,
                                 rater_masks=rm))
    preds = tmp_path / "preds"
    for model, subdirs in (("unet_best", [""]), ("medsam2_oracle", ["A", "B"])):
        for sd in subdirs:
            d = preds / "chaksu" / model / sd
            d.mkdir(parents=True)
            for r in recs:
                Image.fromarray(disc).save(d / f"{r.image_id}_disc.png")
                Image.fromarray(cup).save(d / f"{r.image_id}_cup.png")

    out = tmp_path / "results"
    monkeypatch.setattr(p4_eval, "RESULTS_DIR", out)
    monkeypatch.setattr(p4_eval, "data_paths", lambda: {"preds": preds})
    monkeypatch.setattr(p4_eval, "load_records", lambda ds, paths: recs)
    monkeypatch.setattr(p4_eval, "check_rater_counts", lambda recs: None)
    monkeypatch.setattr(p4_eval, "get_impute_value", lambda paths: 0.5)
    bosch5_calls = []
    monkeypatch.setattr(p4_eval, "write_bosch5_rater_table", lambda paths: bosch5_calls.append(1))
    monkeypatch.setattr(p4_eval, "write_near_copy_rater_table", lambda paths: bosch5_calls.append(2))
    p4_eval.evaluate_dataset("chaksu", allow_unfrozen=True)

    rater = pd.read_csv(out / "rater_vcdr_chaksu.csv")
    assert list(rater["image_id"]) == ["img0", "img1", "img2"]
    assert bosch5_calls == [1, 2]  # Chákṣu の主解析では Bosch 5人版と写しの画像の評価者表も書く
    pred = pd.read_csv(out / "per_image_metrics_chaksu.csv", keep_default_na=False)
    assert list(pred["model"]) == ["unet_best"] * 3 + ["medsam2_oracle"] * 6
    assert list(pred["image_id"][:3]) == ["img0", "img1", "img2"]
    assert list(pred["logo_grader"][3:]) == ["A", "B"] * 3
    assert np.allclose(pred["dice_mean"].astype(float), 1.0)


def test_pred_metrics_cleans_prediction_unless_raw():
    td, tc = _rect(10, 50, 10, 50), _rect(20, 30, 20, 40)
    pd_, pc = td.copy(), tc.copy()
    pd_[55:57, 0:2] = True  # 離れた誤検出の小片
    clean = pred_metrics(pd_, pc, td, tc)
    raw = pred_metrics(pd_, pc, td, tc, clean=False)
    assert clean["vcdr_pred"] == pytest.approx(10 / 40) and clean["dice_disc"] == pytest.approx(1.0)
    assert raw["vcdr_pred"] < clean["vcdr_pred"] and raw["dice_disc"] < 1.0
    assert clean["pred_changed_by_cleaning"] and not raw["pred_changed_by_cleaning"]
    assert not pred_metrics(td, tc, td, tc)["pred_changed_by_cleaning"]
