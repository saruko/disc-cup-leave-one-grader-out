from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from p4_config import CHAKSU_EXCLUDED_RATERS_BOSCH5, PLAN_PATH, plan_hashed_bytes, plan_sha256, require_frozen_plan
from p4_data import (
    SampleRecord,
    _mask_kind,
    _norm_stem,
    build_transforms,
    check_mask_polarity,
    check_rater_counts,
    extract_papila,
    load_disc_cup,
    load_rater_disc_cup,
    papila_contour_to_mask,
    scan_chaksu,
    scan_papila,
)


def test_refuge_bmp_and_png_polarity(tmp_path: Path):
    # REFUGE bmp: 128=disc, 0=cup, 255=background
    disc_bmp = np.full((32, 32), 255, dtype=np.uint8)
    disc_bmp[8:24, 8:24] = 128
    cup_bmp = np.full((32, 32), 255, dtype=np.uint8)
    cup_bmp[12:20, 12:20] = 0
    dp, cp = tmp_path / "0001_disc.bmp", tmp_path / "0001_cup.bmp"
    Image.fromarray(disc_bmp).save(dp)
    Image.fromarray(cup_bmp).save(cp)

    d, c = load_disc_cup(dp, cp, invert=True)
    assert int(d.sum()) == 16 * 16
    assert int(c.sum()) == 8 * 8

    # REFUGE individual png: 255=foreground, 0=background
    disc_png = np.zeros((32, 32), dtype=np.uint8)
    disc_png[8:24, 8:24] = 255
    cup_png = np.zeros((32, 32), dtype=np.uint8)
    cup_png[12:20, 12:20] = 255
    dp2, cp2 = tmp_path / "0001_seg_disc_1.png", tmp_path / "0001_seg_cup_1.png"
    Image.fromarray(disc_png).save(dp2)
    Image.fromarray(cup_png).save(cp2)

    d2, c2 = load_disc_cup(dp2, cp2, invert=False)
    assert np.array_equal(d, d2)
    assert np.array_equal(c, c2)


def _chaksu_real_layout(tmp_path: Path) -> None:
    """配布物と同じ構造（3.0_.../Expert k/<機種>/{Disc,Cup}/*.tif）の合成 Chákṣu。全機種に5人分のマスクを置く。"""
    img_arr = np.zeros((16, 16, 3), dtype=np.uint8)
    mask_arr = np.zeros((16, 16), dtype=np.uint8)
    mask_arr[4:12, 4:12] = 255
    for split, dev, stem, ext in [("Train", "Remidio", "IMG_2636", ".JPG"), ("Train", "Forus", "1", ".png"),
                                  ("Test", "Bosch", "P10_Image1", ".JPG")]:
        _save(tmp_path / split / "1.0_Original_Fundus_Images" / dev / f"{stem}{ext}", img_arr)
        for k in range(1, 6):
            for kind in ("Disc", "Cup"):
                _save(tmp_path / split / "3.0_Doctors_Annotations_Binary_OD_OC" / f"Expert {k}" / dev / kind / f"{stem}.tif",
                      mask_arr)


def test_scan_chaksu_real_layout_and_excluded_raters(tmp_path: Path):
    _chaksu_real_layout(tmp_path)
    by_dev = {r.device: r for r in scan_chaksu(tmp_path)}
    assert set(by_dev) == {"Remidio", "Forus", "Bosch"}
    # 主解析：Forus の Expert1（中身は Expert5 の写し）と Bosch の Expert3（元の輪郭なし）は使わない
    assert sorted(by_dev["Remidio"].rater_masks) == ["Expert1", "Expert2", "Expert3", "Expert4", "Expert5"]
    assert sorted(by_dev["Forus"].rater_masks) == ["Expert2", "Expert3", "Expert4", "Expert5"]
    assert sorted(by_dev["Bosch"].rater_masks) == ["Expert1", "Expert2", "Expert4", "Expert5"]
    assert by_dev["Remidio"].patient_id is None
    assert by_dev["Bosch"].patient_id == "P10"
    assert by_dev["Forus"].rater_masks["Expert2"][0].parent.name == "Disc"
    check_rater_counts(list(by_dev.values()))
    # Bosch 5人版（感度分析）
    by_dev5 = {r.device: r for r in scan_chaksu(tmp_path, excluded=CHAKSU_EXCLUDED_RATERS_BOSCH5)}
    assert len(by_dev5["Bosch"].rater_masks) == 5 and len(by_dev5["Forus"].rater_masks) == 4
    # 品質基準で除く画像は scan_chaksu の段階で落とす
    kept = {r.image_id for r in scan_chaksu(tmp_path, excluded_images={"Train_Remidio_IMG_2636"})}
    assert "Train_Remidio_IMG_2636" not in kept and len(kept) == 2


def test_papila_contour_to_mask_uses_x_then_y():
    # 1列目が x（列）、2列目が y（行）
    pts = np.array([[10, 5], [30, 5], [30, 15], [10, 15]], dtype=float)
    m = papila_contour_to_mask(pts, (40, 50))
    ys, xs = np.nonzero(m)
    assert m.dtype == np.uint8 and set(np.unique(m)) == {0, 255}
    assert ys.min() == 5 and ys.max() in (14, 15) and xs.min() == 10 and xs.max() in (29, 30)
    with pytest.raises(ValueError):
        papila_contour_to_mask(np.array([[1.0, 2.0], [3.0, 4.0]]), (10, 10))


def _papila_zip(tmp_path: Path, dup_differs: bool = False) -> Path:
    import io
    import zipfile

    import pandas as pd

    root = "PapilaDB-PAPILA-abc/"
    zp = tmp_path / "PAPILA.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for iid in ("RET002OD", "RET002OS"):
            buf = io.BytesIO()
            Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(buf, format="JPEG")
            zf.writestr(f"{root}FundusImages/{iid}.jpg", buf.getvalue())
            for kind, (a, b) in (("disc", (5, 35)), ("cup", (12, 28))):
                for k in (1, 2):
                    pts = np.array([[a + 10, a], [b + 10, a], [b + 10, b], [a + 10, b]], dtype=float)
                    txt = "\n".join(f"{x:.4e} {y:.4e}" for x, y in pts)
                    zf.writestr(f"{root}ExpertsSegmentations/Contours/{iid}_{kind}_exp{k}.txt", txt)
        dup = "1 1\n2 2\n3 1" if dup_differs else "\n".join(f"{x:.4e} {y:.4e}" for x, y in
                                                            [[22, 12], [38, 12], [38, 28], [22, 28]])
        zf.writestr(f"{root}ExpertsSegmentations/Contours/RET002OD_cup_exp2 2.txt", dup)
        for eye, diag in (("od", 1), ("os", 2)):
            df = pd.DataFrame([["Age", "Gender", "Diagnosis"], [np.nan, np.nan, np.nan], [47, 0, diag]],
                              index=[np.nan, "ID", "#002"], columns=["Age", "Gender", "Diagnosis"])
            buf = io.BytesIO()
            df.to_excel(buf)
            zf.writestr(f"{root}ClinicalData/patient_data_{eye}.xlsx", buf.getvalue())
    return zp


def test_extract_papila_from_original_zip(tmp_path: Path):
    out = extract_papila(_papila_zip(tmp_path), tmp_path / "papila")
    recs = scan_papila(out)
    assert [r.image_id for r in recs] == ["RET002OD", "RET002OS"]
    assert {r.patient_id for r in recs} == {"RET002"}
    assert [r.glaucoma_label for r in recs] == [1, 2]
    d, c = load_rater_disc_cup(*recs[0].rater_masks["Exp1"])
    assert d.shape == (40, 60)  # 元画像と同じ大きさ
    assert 0 < c.sum() < d.sum()
    assert set(recs[0].rater_masks) == {"Exp1", "Exp2"}


def test_extract_papila_stops_when_duplicate_contour_differs(tmp_path: Path):
    with pytest.raises(RuntimeError, match="重複"):
        extract_papila(_papila_zip(tmp_path, dup_differs=True), tmp_path / "papila")


def test_plan_sha256_and_freeze_guard():
    h = plan_sha256(PLAN_PATH)
    assert len(h) == 64
    assert require_frozen_plan(allow_unfrozen=True) == h


# ---------- 追加：Chákṣu ローダの頑健性 ----------
def test_norm_stem_strips_suffixes_as_documented():
    assert _norm_stem(Path("Image101-1.tif")) == "image101"
    assert _norm_stem(Path("Image101_OD.png")) == "image101"
    assert _norm_stem(Path("Image101_OC-1.png")) == "image101"
    assert _norm_stem(Path("Image101.JPG")) == "image101"
    assert _mask_kind((), "Image101_OD") == "disc"
    assert _mask_kind((), "Image101-OC-1") == "cup"
    assert _mask_kind(("Expert1", "Cup"), "Image101") == "cup"
    # ディレクトリとファイル名が矛盾したら採用しない
    assert _mask_kind(("Cup",), "Image101_OD") is None


def _save(p: Path, arr: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p)


def test_scan_chaksu_suffix_files_and_split_unique_ids(tmp_path: Path):
    img_arr = np.zeros((16, 16, 3), dtype=np.uint8)
    mask_arr = np.zeros((16, 16), dtype=np.uint8)
    mask_arr[4:12, 4:12] = 255
    # Train と Test に同名の画像。マスクは Expert フォルダ直下に _OD / _OC 付きで置く
    for split in ("Train", "Test"):
        _save(tmp_path / split / "1.0_Original_Fundus_Images" / "Forus" / "1.jpg", img_arr)
        for k in range(1, 6):
            base = tmp_path / split / "3.0_Doctors_Annotations_Binary_OD_OC" / "Forus" / f"Expert {k}"
            _save(base / "1_OD-1.png", mask_arr)
            _save(base / "1_OC-1.png", mask_arr)
    recs = scan_chaksu(tmp_path, excluded={})
    assert sorted(r.image_id for r in recs) == ["Test_Forus_1", "Train_Forus_1"]
    assert all(len(r.rater_masks) == 5 for r in recs)
    for r in recs:
        dp, cp = r.rater_masks["Expert1"]
        assert dp.name == "1_OD-1.png" and cp.name == "1_OC-1.png"
    # 主解析の除外（Forus の Expert1）を当てると 4 人になり、仕様どおりの人数になる
    check_rater_counts(scan_chaksu(tmp_path))


def test_scan_chaksu_duplicate_normalized_keys_raise(tmp_path: Path):
    img_arr = np.zeros((8, 8, 3), dtype=np.uint8)
    _save(tmp_path / "Train" / "1.0_Original_Fundus_Images" / "Forus" / "1.jpg", img_arr)
    _save(tmp_path / "Train" / "1.0_Original_Fundus_Images" / "Forus" / "1-1.png", img_arr)
    (tmp_path / "Train" / "3.0_Doctors_Annotations_Binary_OD_OC" / "Forus").mkdir(parents=True)
    with pytest.raises(RuntimeError):
        scan_chaksu(tmp_path)


def _rec(device: str, n_raters: int, iid: str, dataset: str = "Chaksu", order=(1, 2, 4, 5, 3)) -> SampleRecord:
    raters = {f"Expert{k}": (Path("d"), Path("c")) for k in order[:n_raters]}
    return SampleRecord(dataset, "Train", iid, None, device, Path("x"), None, None, raters)


def test_check_rater_counts_raises_on_missing_grader():
    check_rater_counts([_rec("Remidio", 5, "a"), _rec("Bosch", 4, "b")])
    with pytest.raises(RuntimeError):
        check_rater_counts([_rec("Remidio", 4, "a")])
    with pytest.raises(RuntimeError):
        check_rater_counts([])


def test_chaksu_inventory_check():
    from p4_verify_data import check_chaksu_inventory

    # 主解析の枚数（品質基準と重複で除いた後）：Remidio 1,066・Forus 126・Bosch 138
    good = (
        [_rec("Remidio", 5, f"r{i}") for i in range(797)]
        + [_rec("Forus", 4, f"f{i}", order=(2, 3, 4, 5)) for i in range(126)]
        + [_rec("Bosch", 4, f"b{i}") for i in range(138)]
    )
    check_chaksu_inventory(good)
    with pytest.raises(RuntimeError, match="除いた画像"):  # 除外一覧の画像が残っている
        check_chaksu_inventory(good[1:] + [_rec("Remidio", 5, "Train_Remidio_IMG_3480")])
    with pytest.raises(RuntimeError, match="除いた画像"):  # 重複で除く画像が残っている
        check_chaksu_inventory(good[:-1] + [_rec("Bosch", 4, "Train_Bosch_Image120")])
    with pytest.raises(RuntimeError):  # 枚数不足
        check_chaksu_inventory(good[1:])
    with pytest.raises(RuntimeError):  # image_id 重複
        check_chaksu_inventory(good[:-1] + [_rec("Bosch", 4, "b0")])
    with pytest.raises(RuntimeError):  # Bosch に Expert3 がある（評価者数も 5 で仕様と異なる）
        check_chaksu_inventory(good[:-1] + [_rec("Bosch", 5, "bx")])
    with pytest.raises(RuntimeError):  # 人数は 4 でも、使わない Expert3 が入っている
        check_chaksu_inventory(good[:-1] + [_rec("Bosch", 4, "by", order=(1, 2, 3, 5))])
    with pytest.raises(RuntimeError):  # Forus に Expert1 がある
        check_chaksu_inventory(good[:797] + [_rec("Forus", 4, "fx", order=(1, 2, 3, 4))] + good[798:])


# ---------- 追加：REFUGE マスク極性の確認 ----------
def _refuge_pair(tmp_path: Path, i: int, cup_value_for_rim: int) -> tuple[str, Path, Path]:
    disc_bmp = np.full((40, 40), 255, dtype=np.uint8)
    disc_bmp[8:32, 8:32] = 128
    disc_bmp[14:24, 14:26] = 0
    cup_bmp = np.full((40, 40), 255, dtype=np.uint8)
    cup_bmp[8:32, 8:32] = cup_value_for_rim  # 正しい極性なら 255（背景）
    cup_bmp[14:24, 14:26] = 0
    dp, cp = tmp_path / f"{i}_disc.bmp", tmp_path / f"{i}_cup.bmp"
    Image.fromarray(disc_bmp).save(dp)
    Image.fromarray(cup_bmp).save(cp)
    return (str(i), dp, cp)


def test_mask_polarity_check(tmp_path: Path):
    ok = [_refuge_pair(tmp_path, i, 255) for i in range(3)]
    res = check_mask_polarity(ok, invert=True)
    assert res["cup_unique_values"] == [0, 255] and res["disc_unique_values"] == [0, 128, 255]
    assert 0.2 <= res["median_vcdr"] <= 0.8
    (tmp_path / "bad").mkdir()
    # cup.bmp の rim が 128 のまま（cup = disc 全体に読める）なら停止する
    bad = [_refuge_pair(tmp_path / "bad", i, 128) for i in range(3)]
    with pytest.raises(RuntimeError):
        check_mask_polarity(bad, invert=True)
    # 逆極性（前景を > 127 として読む）も vCDR の範囲で検出する
    with pytest.raises(RuntimeError):
        check_mask_polarity(ok, invert=False)


# ---------- 追加：計画書ハッシュは「逸脱の記録」より上だけ ----------
def test_plan_hash_ignores_deviation_log(tmp_path: Path):
    body = "# 計画\n\n本文\n\n---\n\n## 8. 逸脱の記録\n\n（なし）\n"
    p = tmp_path / "plan.md"
    p.write_text(body, encoding="utf-8")
    h0 = plan_sha256(p)
    p.write_text(body + "- 2027-01-01：理由つきの逸脱\n", encoding="utf-8")
    assert plan_sha256(p) == h0
    p.write_text(body.replace("本文", "本文を変更"), encoding="utf-8")
    assert plan_sha256(p) != h0
    p.write_text("# 見出しなし\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        plan_sha256(p)


def test_real_plan_has_deviation_heading():
    assert plan_hashed_bytes(PLAN_PATH) != PLAN_PATH.read_bytes()


# ---------- 追加：再現性（乱数シード） ----------
def test_train_augmentation_is_reproducible_with_seed():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    tf1, tf2 = build_transforms(True, img_size=32, seed=5), build_transforms(True, img_size=32, seed=5)
    out1 = [tf1(image=img)["image"] for _ in range(4)]
    out2 = [tf2(image=img)["image"] for _ in range(4)]
    assert all(np.array_equal(x, y) for x, y in zip(out1, out2))


def test_seed_everything_and_worker_seeding(monkeypatch):
    import torch

    import p4_train

    p4_train.seed_everything(123)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    class _DS:
        def __init__(self):
            self.tf = build_transforms(True, img_size=16, seed=None)

    class _Info:
        dataset = _DS()

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: _Info)
    torch.manual_seed(77)
    p4_train.seed_worker(0)
    assert _Info.dataset.tf.seed == torch.initial_seed() % 2**32


# ---------- 追加：評価者別マスクの極性確認（Chákṣu・PAPILA）とマスクの詰め込み ----------
def _png_pair(d: Path, iid: str, g: str, fg: int, bg: int) -> tuple[Path, Path]:
    disc = np.full((40, 40), bg, dtype=np.uint8)
    disc[8:32, 8:32] = fg
    cup = np.full((40, 40), bg, dtype=np.uint8)
    cup[14:26, 14:26] = fg
    dp, cp = d / f"{iid}_{g}_disc.png", d / f"{iid}_{g}_cup.png"
    Image.fromarray(disc).save(dp)
    Image.fromarray(cup).save(cp)
    return dp, cp


def test_rater_polarity_rows_checks_every_rater(tmp_path: Path):
    from p4_verify_data import rater_polarity_rows

    def recs(fg_b: int, bg_b: int) -> list[SampleRecord]:
        out = []
        for i in range(3):
            iid = f"img{i}"
            out.append(SampleRecord(
                dataset="Chaksu", split="Test", image_id=iid, patient_id=None, device="Remidio",
                image_path=tmp_path / f"{iid}.png", consensus_disc_path=None, consensus_cup_path=None,
                rater_masks={"A": _png_pair(tmp_path, iid, "A", 255, 0), "B": _png_pair(tmp_path, iid, "B", fg_b, bg_b)},
            ))
        return out

    rows = rater_polarity_rows(recs(255, 0), "Chaksu")
    assert [r["mask_type"] for r in rows] == ["Chaksu A", "Chaksu B"]
    assert all(r["n"] == 3 for r in rows)
    # 評価者 B だけ {0, 1} 値（> 127 で全ゼロになる）なら停止する
    with pytest.raises(RuntimeError):
        rater_polarity_rows(recs(1, 0), "Chaksu")
    # 評価者 B だけ反転（前景 0・背景 255）でも停止する
    with pytest.raises(RuntimeError):
        rater_polarity_rows(recs(0, 255), "Chaksu")


def test_pack_unpack_mask_roundtrip():
    from p4_predict import pack_mask, unpack_mask

    rng = np.random.default_rng(0)
    for shape in ((7, 13), (64, 64), (5, 3)):
        m = rng.random(shape) > 0.5
        p = pack_mask(m)
        assert p[0].nbytes <= m.size // 8 + 1
        assert np.array_equal(unpack_mask(p), m)


def test_write_bosch5_rater_table_includes_expert3(tmp_path: Path, monkeypatch):
    import pandas as pd

    import p4_eval

    _chaksu_real_layout(tmp_path / "processed" / "chaksu")
    monkeypatch.setattr(p4_eval, "RESULTS_DIR", tmp_path)
    p4_eval.write_bosch5_rater_table({"processed": tmp_path / "processed"})
    df = pd.read_csv(tmp_path / "rater_vcdr_chaksu_bosch5.csv")
    assert list(df["device"]) == ["Bosch"] and int(df["n_raters"].iloc[0]) == 5
    assert np.isfinite(df["vcdr_Expert3"].iloc[0]) and np.isfinite(df["vcdr_logo_Expert3"].iloc[0])


# ---------- 評価者マスクの品質基準（計画書 §2.2） ----------
def _qc_rec(tmp_path: Path, iid: str, masks: dict[str, tuple[np.ndarray, np.ndarray]]) -> SampleRecord:
    raters = {}
    for g, (d, c) in masks.items():
        dp, cp = tmp_path / f"{iid}_{g}_d.png", tmp_path / f"{iid}_{g}_c.png"
        Image.fromarray(d.astype(np.uint8) * 255).save(dp)
        Image.fromarray(c.astype(np.uint8) * 255).save(cp)
        raters[g] = (dp, cp)
    return SampleRecord("Chaksu", "Train", iid, None, "Remidio", Path("x"), None, None, raters)


def _disc_cup(r_disc: int, r_cup: int, size: int = 80) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[:size, :size]
    rr = (yy - size // 2) ** 2 + (xx - size // 2) ** 2
    return rr <= r_disc ** 2, rr <= r_cup ** 2


def test_mask_qc_flags_swapped_and_open_masks(tmp_path: Path):
    from p4_data import mask_qc_flags
    from p4_verify_data import check_mask_qc

    d, c = _disc_cup(30, 12)
    speck = np.zeros_like(d)
    speck[0:2, 0:2] = True  # 焼き込みの文字のような小片は整形で消え、基準には当たらない
    ok = _qc_rec(tmp_path, "ok", {f"E{k}": (d | speck, c | speck) for k in range(1, 5)})
    swapped = _qc_rec(tmp_path, "swap", {**{f"E{k}": (d, c) for k in range(1, 4)}, "E4": (c, c)})
    ring = d & ~_disc_cup(29, 0)[0]
    ring[38:42, 0:20] = False  # 閉じていない輪郭線
    open_ = _qc_rec(tmp_path, "open", {**{f"E{k}": (d, c) for k in range(1, 4)}, "E4": (ring, c)})
    changes: list[dict] = []
    flags = mask_qc_flags([ok, swapped, open_], changes)
    assert {(c["image_id"], c["rater"]) for c in changes if c["disc_changed"]} == {("ok", f"E{k}") for k in range(1, 5)}
    assert {(f["image_id"], f["rater"]) for f in flags} == {("swap", "E4"), ("open", "E4")}
    assert {f["reason"] for f in flags if f["image_id"] == "swap"} == {"cup_ge_disc;disc_vs_others"}
    check_mask_qc(flags, {"swap", "open"}, "test")
    with pytest.raises(RuntimeError, match="一致しません"):
        check_mask_qc(flags, {"swap"}, "test")
    # 大きめに描いた乳頭（2倍超）は不備とみなさない
    big = _qc_rec(tmp_path, "big", {**{f"E{k}": (d, c) for k in range(1, 4)}, "E4": _disc_cup(39, 12)})
    assert mask_qc_flags([big]) == []


def test_find_duplicate_images_keeps_first_id(tmp_path: Path):
    from p4_data import find_duplicate_images
    from p4_verify_data import check_duplicates

    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)
    recs = []
    for iid, arr in (("X_b", a), ("X_a", a), ("X_c", b)):
        p = tmp_path / f"{iid}.png"
        Image.fromarray(arr).save(p)
        recs.append(SampleRecord("Chaksu", "Train", iid, None, "Bosch", p, None, None, {}))
    found = find_duplicate_images(recs)
    assert found == {"X_b": "X_a"}
    check_duplicates(found, {"X_b": "X_a"}, "test")
    with pytest.raises(RuntimeError, match="重複"):
        check_duplicates(found, {}, "test")



def test_near_copy_flags_detects_copied_rater(tmp_path: Path):
    from p4_data import near_copy_flags
    from p4_verify_data import check_near_copy

    d, c = _disc_cup(30, 12)
    d2, c2 = _disc_cup(28, 10)
    d3, c3 = _disc_cup(32, 14)
    # 独立な3人：形が少しずつ違う
    ok = _qc_rec(tmp_path, "ok", {"E1": (d, c), "E2": (d2, c2), "E3": (d3, c3)})
    # E3 が E1 の写し（乳頭も陥凹も同一）
    copy = _qc_rec(tmp_path, "copy", {"E1": (d, c), "E2": (d2, c2), "E3": (d.copy(), c.copy())})
    # E3 の乳頭だけが E2 の写し
    disc_only = _qc_rec(tmp_path, "disc", {"E1": (d, c), "E2": (d2, c2), "E3": (d2.copy(), c3)})
    # 陥凹を描かなかった2人（どちらも空）は写しとみなさない
    empty = np.zeros_like(c)
    no_cup = _qc_rec(tmp_path, "nocup", {"E1": (d, empty), "E2": (d2, empty), "E3": (d3, c3)})
    flags = near_copy_flags([ok, copy, disc_only, no_cup])
    got = {(f["image_id"], f["rater"], f["reason"]) for f in flags}
    assert got == {("copy", "E1-E3", "near_copy_disc;near_copy_cup"), ("disc", "E2-E3", "near_copy_disc")}
    check_near_copy(flags, {"copy", "disc"}, "test")
    with pytest.raises(RuntimeError, match="一致しません"):
        check_near_copy(flags, {"copy"}, "test")


def test_scan_refuge_drops_near_copy_images_only_in_test(tmp_path: Path):
    from p4_data import scan_refuge

    for split in ("Test-400", "Training-400"):
        for cid in ("0485", "0001"):
            cdir = tmp_path / split / cid
            cdir.mkdir(parents=True)
            for f in (f"{cid}.jpg", f"{cid}_disc.bmp", f"{cid}_cup.bmp"):
                (cdir / f).write_bytes(b"x")
    assert [r.image_id for r in scan_refuge(tmp_path, "Test-400")] == ["0001"]
    assert [r.image_id for r in scan_refuge(tmp_path, "Test-400", excluded_images=set())] == ["0001", "0485"]
    assert [r.image_id for r in scan_refuge(tmp_path, "Training-400")] == ["0001", "0485"]
