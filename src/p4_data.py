"""
データセット展開・読み込み・PyTorch Dataset（REFUGE / Chákṣu / PAPILA）。
各データセット固有のマスク極性・ディレクトリ構造をここで吸収し、
評価・学習側へは統一形式（bool マスク, cup ⊆ disc 保証）を渡す。
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from p4_config import (
    CHAKSU_DEVICES,
    CHAKSU_DROPPED_IMAGES,
    CHAKSU_EXCLUDED_RATERS,
    CHAKSU_EXPERTS,
    IMG_SIZE,
    MASK_QC_CUP_DISC_MAX,
    MASK_QC_DISC_MIN_RATIO,
    NEAR_COPY_CUP_DICE,
    NEAR_COPY_DISC_DICE,
    REFUGE_TEST_NEAR_COPY_IMAGES,
    expected_n_raters,
)
from p4_metrics import clean_disc_cup, clean_mask, compute_dice, compute_vcdr, enforce_cup_in_disc
from p4_models import IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class SampleRecord:
    dataset: str
    split: str
    image_id: str
    patient_id: str | None
    device: str
    image_path: Path
    consensus_disc_path: Path | None
    consensus_cup_path: Path | None
    # {rater_name: (disc_path, cup_path)}
    rater_masks: dict[str, tuple[Path, Path]]
    glaucoma_label: int | None = None


def load_binary_mask(path: Path, invert: bool = False) -> np.ndarray:
    """グレースケール画像を読み込み2値 bool マスクを返す。"""
    arr = np.array(Image.open(path).convert("L"))
    if invert:
        # REFUGE .bmp: 128=disc, 0=cup, 255=background -> < 255 が前景
        return arr < 255
    return arr > 127


def load_disc_cup(disc_path: Path, cup_path: Path, invert: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """disc / cup マスクを読み込み cup ⊆ disc を保証する。"""
    d = load_binary_mask(disc_path, invert=invert)
    c = load_binary_mask(cup_path, invert=invert)
    return enforce_cup_in_disc(d, c)


def load_rater_disc_cup(disc_path: Path, cup_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """評価者別マスク（Chákṣu・REFUGE Test-400・PAPILA）を読み、整形して cup ⊆ disc を保証する（計画書 §4.1）。"""
    return clean_disc_cup(load_binary_mask(disc_path), load_binary_mask(cup_path))


def mask_qc_flags(recs: list["SampleRecord"], changes: list[dict] | None = None) -> list[dict]:
    """
    評価者マスクの品質基準（計画書 §2.2）に該当する評価者マスクを返す。
    changes にリストを渡すと、評価者マスクごとに整形で変わったか（disc_changed, cup_changed）を書き足す。
    disc・cup はそれぞれ clean_mask で整形し、cup ⊆ disc を保証する前の面積で判定する。
    - cup 面積 ≥ MASK_QC_CUP_DISC_MAX × 同じ評価者の disc 面積（欄の取り違え）
    - disc 面積 ÷ 同じ画像の他の評価者の disc 面積の中央値 < MASK_QC_DISC_MIN_RATIO（閉じていない輪郭など）
    """
    out: list[dict] = []
    for rec in recs:
        areas = {}
        for g, (dp, cp) in sorted(rec.rater_masks.items()):
            d, c = load_binary_mask(dp), load_binary_mask(cp)
            dc, cc = clean_mask(d), clean_mask(c)
            areas[g] = (int(dc.sum()), int(cc.sum()))
            if changes is not None:
                changes.append({"dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id, "rater": g,
                                "disc_changed": bool((dc != d).any()), "cup_changed": bool((cc != c).any())})
        for g, (da, ca) in areas.items():
            others = [a[0] for h, a in areas.items() if h != g]
            ratio_other = da / float(np.median(others)) if others and np.median(others) > 0 else float("nan")
            cup_disc = ca / da if da > 0 else float("inf")
            reasons = []
            if cup_disc >= MASK_QC_CUP_DISC_MAX:
                reasons.append("cup_ge_disc")
            if np.isfinite(ratio_other) and ratio_other < MASK_QC_DISC_MIN_RATIO:
                reasons.append("disc_vs_others")
            if reasons:
                out.append({"dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id, "rater": g,
                            "disc_area": da, "cup_area": ca, "cup_disc_ratio": cup_disc,
                            "disc_vs_others": ratio_other, "reason": ";".join(reasons)})
    return out


def rater_pair_dice(rec: "SampleRecord") -> list[dict]:
    """
    同じ画像の評価者の全組について、整形後（cup ⊆ disc を保証する前）の disc・cup の Dice を返す。
    どちらかのマスクが空なら NaN にする（空どうしを一致とみなさない）。
    """
    from itertools import combinations


    ms = {g: (clean_mask(load_binary_mask(dp)), clean_mask(load_binary_mask(cp)))
          for g, (dp, cp) in sorted(rec.rater_masks.items())}
    def _d(x: np.ndarray, y: np.ndarray) -> float:
        return compute_dice(x, y) if x.any() and y.any() else float("nan")

    return [{"pair": f"{a}-{b}", "dice_disc": _d(ms[a][0], ms[b][0]), "dice_cup": _d(ms[a][1], ms[b][1])}
            for a, b in combinations(sorted(ms), 2)]


def near_copy_flags(recs: list["SampleRecord"]) -> list[dict]:
    """
    2人の評価者のマスクがほぼ同一の組（写し）を返す（計画書 §2.2）。
    整形後の disc の Dice ≥ NEAR_COPY_DISC_DICE、または cup の Dice ≥ NEAR_COPY_CUP_DICE の組が当たる。
    """
    out: list[dict] = []
    for rec in recs:
        for p in rater_pair_dice(rec):
            reasons = []
            if p["dice_disc"] >= NEAR_COPY_DISC_DICE:
                reasons.append("near_copy_disc")
            if p["dice_cup"] >= NEAR_COPY_CUP_DICE:
                reasons.append("near_copy_cup")
            if reasons:
                out.append({"dataset": rec.dataset, "device": rec.device, "image_id": rec.image_id,
                            "rater": p["pair"], "dice_disc": p["dice_disc"], "dice_cup": p["dice_cup"],
                            "reason": ";".join(reasons)})
    return out


def find_duplicate_images(recs: list["SampleRecord"]) -> dict[str, str]:
    """
    全画素が一致する画像の組を探し、{除く画像: 残す画像} を返す。同じ画素の画像のうち image_id の並びで最初のものを残す。
    """
    import hashlib

    groups: dict[str, list[str]] = {}
    for rec in sorted(recs, key=lambda r: r.image_id):
        a = np.asarray(Image.open(rec.image_path).convert("RGB"))
        h = hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()
        groups.setdefault(h, []).append(rec.image_id)
    return {d: ids[0] for ids in groups.values() if len(ids) > 1 for d in ids[1:]}


# ---------- REFUGE ----------
def extract_refuge(zip_path: Path, out_dir: Path) -> Path:
    """REFUGE.zip から __MACOSX を除いて Training-400 / Validation-400 / Test-400 を展開する。"""
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = ("REFUGE/Training-400/", "REFUGE/Validation-400/", "REFUGE/Test-400/", "REFUGE/REFUGE")
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or name.endswith(".DS_Store") or name.endswith("/"):
                continue
            if not name.startswith(wanted):
                continue
            if "_cropped" in name or name.endswith(".xlsx") or "staple1and2" in name:
                continue
            rel = Path(name).relative_to("REFUGE")
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dst, "wb") as out:
                out.write(src.read())
    marker.write_text("ok\n", encoding="utf-8")
    return out_dir


def scan_refuge(refuge_dir: Path, split: str, excluded_images: set[str] | frozenset[str] | None = None) -> list[SampleRecord]:
    """
    展開済み REFUGE の指定 split (Training-400 / Validation-400 / Test-400) を走査する。
    excluded_images：除く画像（既定は Test-400 だけ、写しの基準で除く REFUGE_TEST_NEAR_COPY_IMAGES。除かないなら空を渡す）。
    """
    if excluded_images is None:
        excluded_images = REFUGE_TEST_NEAR_COPY_IMAGES if split == "Test-400" else frozenset()
    split_dir = refuge_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"REFUGE split が見つかりません: {split_dir}")
    device = "Zeiss_Visucam_500" if split == "Training-400" else "Canon_CR2"
    records: list[SampleRecord] = []
    for case_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        cid = case_dir.name
        if cid in excluded_images:
            continue
        img_p = case_dir / f"{cid}.jpg"
        disc_bmp = case_dir / f"{cid}_disc.bmp"
        cup_bmp = case_dir / f"{cid}_cup.bmp"
        if not (img_p.exists() and disc_bmp.exists() and cup_bmp.exists()):
            continue
        raters: dict[str, tuple[Path, Path]] = {}
        for k in range(1, 8):
            dp = case_dir / f"{cid}_seg_disc_{k}.png"
            cp = case_dir / f"{cid}_seg_cup_{k}.png"
            if dp.exists() and cp.exists():
                raters[f"Rater{k}"] = (dp, cp)
        records.append(
            SampleRecord(
                dataset="REFUGE",
                split=split,
                image_id=cid,
                patient_id=None,
                device=device,
                image_path=img_p,
                consensus_disc_path=disc_bmp,
                consensus_cup_path=cup_bmp,
                rater_masks=raters,
            )
        )
    return records


def refuge_train_mean_vcdr(refuge_dir: Path) -> dict[str, float]:
    """
    REFUGE Training-400 の融合マスクから平均 vCDR を計算する。
    モデル失敗例（disc 空・予測なし）を補完する「情報なしの予測値」として使う。
    """
    recs = scan_refuge(refuge_dir, "Training-400")
    if len(recs) != 400:
        raise RuntimeError(f"REFUGE Training-400 枚数異常: {len(recs)}")
    v = np.array(
        [compute_vcdr(*load_disc_cup(r.consensus_disc_path, r.consensus_cup_path, invert=True)) for r in recs],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(v)):
        raise RuntimeError("REFUGE Training-400 の融合マスクに disc が空の画像があります")
    return {"mean_vcdr": float(v.mean()), "n": int(v.size)}


def check_mask_polarity(
    pairs: list[tuple[str, Path, Path]],
    invert: bool,
    median_range: tuple[float, float] = (0.2, 0.8),
) -> dict:
    """
    マスク極性の確認：(image_id, disc_path, cup_path) の各組について
    生の画素値の種類を集計し、全画像で cup 面積 < disc 面積、vCDR の中央値が median_range 内かを検証する。
    条件を満たさなければ RuntimeError で停止する。
    """
    disc_vals: set[int] = set()
    cup_vals: set[int] = set()
    bad: list[str] = []
    vcdrs: list[float] = []
    for iid, dp, cp in pairs:
        disc_vals.update(int(x) for x in np.unique(np.array(Image.open(dp).convert("L"))))
        cup_vals.update(int(x) for x in np.unique(np.array(Image.open(cp).convert("L"))))
        d = load_binary_mask(dp, invert=invert)
        c = load_binary_mask(cp, invert=invert)
        if not (int(c.sum()) < int((d | c).sum())):
            bad.append(iid)
        vcdrs.append(compute_vcdr(d, c))
    med = float(np.nanmedian(vcdrs)) if vcdrs else float("nan")
    out = {
        "n": len(pairs),
        "disc_unique_values": sorted(disc_vals),
        "cup_unique_values": sorted(cup_vals),
        "n_cup_not_smaller": len(bad),
        "median_vcdr": med,
    }
    if bad:
        raise RuntimeError(f"cup 面積 >= disc 面積の画像があります（極性の誤りの疑い）: {bad[:10]} ... {out}")
    if not (median_range[0] <= med <= median_range[1]):
        raise RuntimeError(f"vCDR 中央値 {med:.3f} が想定範囲 {median_range} の外です（極性の誤りの疑い）: {out}")
    return out


def check_rater_counts(recs: list["SampleRecord"]) -> None:
    """
    全画像の評価者数が仕様どおり（Chákṣu は Remidio 5人・Forus 4人・Bosch 4人、REFUGE Test-400 7人、PAPILA 2人）かを確認する。
    1枚でも不足があれば RuntimeError で停止する。
    """
    if not recs:
        raise RuntimeError("レコードが0件です")
    bad = []
    for r in recs:
        exp = expected_n_raters(r.dataset, r.device)
        if len(r.rater_masks) != exp:
            bad.append((r.image_id, len(r.rater_masks), exp))
    if bad:
        raise RuntimeError(f"評価者数が仕様と異なる画像が {len(bad)} 枚あります（image_id, 実数, 期待）: {bad[:10]}")


# ---------- Chákṣu ----------
def extract_chaksu(raw_dir: Path, out_dir: Path) -> Path:
    """Chákṣu の Train.zip / Test.zip から tier 1.0 (画像) と tier 3.0 (評価者別2値マスク) を展開する。"""
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        return out_dir
    train_zip = raw_dir / "Train.zip"
    test_zip = raw_dir / "Test.zip"
    if not (train_zip.exists() and test_zip.exists()):
        raise FileNotFoundError(
            f"Chákṣu の Train.zip / Test.zip が見つかりません: {raw_dir}\n"
            "Figshare (https://doi.org/10.6084/m9.figshare.20123135) から手動配置してください。"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_tokens = (
        "1.0_Original_Fundus_Images",
        "3.0_Doctors_Annotations_Binary_OD_OC",
        "5.0_OD_OC_Mean_Median_Majority_STAPLE",
        "6.0_Glaucoma_Decision",
    )
    for zpath in (train_zip, test_zip):
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                name = info.filename
                if info.is_dir() or "__MACOSX" in name or name.endswith(".DS_Store"):
                    continue
                if not any(tok in name for tok in keep_tokens):
                    continue
                dst = out_dir / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(dst, "wb") as out:
                    out.write(src.read())
    marker.write_text("ok\n", encoding="utf-8")
    return out_dir


_STEM_SUFFIX_RE = re.compile(r"([_-](od|oc|disc|cup)|-1)$")
_KIND_SUFFIX_RE = re.compile(r"[_-](od|oc|disc|cup)(-1)?$")


def _norm_stem(p: Path) -> str:
    """Chákṣu のファイル名揺れ（-1, _OD, _OC, _disc, _cup, 拡張子差等）を吸収する正規化キー。"""
    s = p.stem.lower().strip()
    prev = None
    while prev != s:
        prev = s
        s = _STEM_SUFFIX_RE.sub("", s).strip()
    return s


def _mask_kind(rel_parts: tuple[str, ...], stem: str) -> str | None:
    """
    評価者マスクが disc か cup かを判定する。
    ディレクトリ名（Disc / Cup / OD / OC）とファイル名末尾（_OD / _OC / _disc / _cup）の双方を見る。
    両方の手がかりが矛盾する、または手がかりがない場合は None。
    """
    kinds: set[str] = set()
    for part in (x.lower() for x in rel_parts):
        if "disc" in part or part == "od":
            kinds.add("disc")
        if "cup" in part or part == "oc":
            kinds.add("cup")
    m = _KIND_SUFFIX_RE.search(stem.lower())
    if m:
        kinds.add("disc" if m.group(1) in ("od", "disc") else "cup")
    return kinds.pop() if len(kinds) == 1 else None


def _find_subdir_case_insensitive(root: Path, token: str) -> list[Path]:
    t = token.lower()
    return [p for p in root.rglob("*") if p.is_dir() and t in p.name.lower()]


def scan_chaksu(
    chaksu_dir: Path,
    excluded: dict[str, tuple[str, ...]] | None = None,
    excluded_images: dict[str, str] | set[str] | None = None,
) -> list[SampleRecord]:
    """
    展開済み Chákṣu ディレクトリを走査し、画像と評価者別マスク（Expert1..5）を対応付ける。
    excluded：機種ごとに使わない評価者（既定は CHAKSU_EXCLUDED_RATERS。Forus の Expert1、Bosch の Expert3）。
    excluded_images：除く画像の image_id（既定は CHAKSU_DROPPED_IMAGES＝品質基準と重複。除かないなら空を渡す）。
    """
    if excluded is None:
        excluded = CHAKSU_EXCLUDED_RATERS
    if excluded_images is None:
        excluded_images = CHAKSU_DROPPED_IMAGES
    records: list[SampleRecord] = []
    # Train / Test の両方を走査（Chákṣu はすべて検証用）
    orig_roots = _find_subdir_case_insensitive(chaksu_dir, "1.0_original_fundus_images")
    if not orig_roots:
        raise FileNotFoundError(f"1.0_Original_Fundus_Images が見つかりません: {chaksu_dir}")

    for orig_root in sorted(orig_roots):
        parent_split = orig_root.parent
        split_name = parent_split.name
        bin_roots = [
            p for p in parent_split.iterdir()
            if p.is_dir() and "3.0_" in p.name and "binary" in p.name.lower()
        ]
        if not bin_roots:
            continue
        bin_root = bin_roots[0]

        for dev in CHAKSU_DEVICES:
            dev_img_dirs = [p for p in orig_root.iterdir() if p.is_dir() and dev.lower() in p.name.lower()]
            if not dev_img_dirs:
                continue
            dev_img_dir = dev_img_dirs[0]

            # 評価者別の disc / cup マスク索引を作成
            # 配布物の構造は 3.0_.../Expert 1/Remidio/Disc/*.tif。機種・評価者・種類のフォルダの順は問わない
            rater_index: dict[str, dict[str, dict[str, Path]]] = {
                e: {"disc": {}, "cup": {}} for e in CHAKSU_EXPERTS
            }
            for p in sorted(bin_root.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                    continue
                # 判定は 3.0 フォルダより下の相対パスだけで行う（上位パス名の誤検出を防ぐ）
                all_dirs = p.relative_to(bin_root).parts[:-1]
                dev_parts = [x for x in all_dirs if dev.lower() in x.lower()]
                if len(dev_parts) != 1:
                    continue
                rel_dirs = tuple(x for x in all_dirs if x not in dev_parts)
                parts_l = [x.lower() for x in rel_dirs]
                exp_match = None
                for e in CHAKSU_EXPERTS:
                    num = e[-1]
                    if any(
                        re.search(rf"expert[\s_-]*{num}\b|doctor[\s_-]*{num}\b", part)
                        for part in parts_l
                    ):
                        exp_match = e
                        break
                if exp_match is None or exp_match in excluded.get(dev, ()):
                    continue
                kind = _mask_kind(rel_dirs, p.stem)
                if kind is None:
                    continue
                key = _norm_stem(p)
                if key in rater_index[exp_match][kind]:
                    raise RuntimeError(
                        f"Chákṣu {dev} {exp_match} {kind} で正規化キーが重複: "
                        f"{rater_index[exp_match][kind][key]} / {p}"
                    )
                rater_index[exp_match][kind][key] = p

            seen_keys: dict[str, Path] = {}
            for img_p in sorted(p for p in dev_img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS):
                key = _norm_stem(img_p)
                if key in seen_keys:
                    raise RuntimeError(f"Chákṣu {split_name}/{dev} で画像の正規化キーが重複: {seen_keys[key]} / {img_p}")
                seen_keys[key] = img_p
                raters: dict[str, tuple[Path, Path]] = {}
                for e in CHAKSU_EXPERTS:
                    dp = rater_index[e]["disc"].get(key)
                    cp = rater_index[e]["cup"].get(key)
                    if dp is not None and cp is not None:
                        raters[e] = (dp, cp)
                # Bosch はファイル名に患者ID（例: P10_Image1）を含む
                m_pid = re.match(r"^(P\d+)_", img_p.stem, flags=re.IGNORECASE) if dev == "Bosch" else None
                pid = m_pid.group(1).upper() if m_pid else None
                records.append(
                    SampleRecord(
                        dataset="Chaksu",
                        split=split_name,
                        # Train / Test で同名ファイルがありうるため split を含めて一意にする
                        image_id=f"{split_name}_{dev}_{img_p.stem}",
                        patient_id=pid,
                        device=dev,
                        image_path=img_p,
                        consensus_disc_path=None,
                        consensus_cup_path=None,
                        rater_masks=raters,
                    )
                )
    return [r for r in records if r.image_id not in excluded_images]


# ---------- PAPILA ----------
PAPILA_ZIP = "PAPILA.zip"


def papila_contour_to_mask(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    PAPILA の輪郭座標（1列目 x、2列目 y、元画像の画素単位）を塗りつぶした 0/255 のマスク。
    配布物の HelpCode/utils.py の contour_to_mask と同じく skimage.draw.polygon を使う。
    """
    from skimage.draw import polygon

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError(f"輪郭座標の形が不正です: {pts.shape}")
    mask = np.zeros(shape, dtype=np.uint8)
    rr, cc = polygon(pts[:, 1], pts[:, 0], shape=shape)
    mask[rr, cc] = 255
    return mask


def _papila_diagnosis(zf: zipfile.ZipFile, root: str) -> dict[str, int]:
    """ClinicalData の右眼・左眼の表から {image_id: 診断（0 正常、1 緑内障、2 疑い）} を作る。"""
    import io

    import pandas as pd

    out: dict[str, int] = {}
    for eye in ("OD", "OS"):
        df = pd.read_excel(io.BytesIO(zf.read(f"{root}ClinicalData/patient_data_{eye.lower()}.xlsx")), index_col=0)
        for idx, diag in df["Diagnosis"].items():
            m = re.fullmatch(r"#(\d{3})", str(idx).strip())
            if m:
                out[f"RET{m.group(1)}{eye}"] = int(diag)
    return out


def extract_papila(zip_path: Path, out_dir: Path) -> Path:
    """
    PAPILA の原本（figshare の PAPILA.zip、PAPILAv1.1）から、元画像と2人の評価者の輪郭を塗りつぶしたマスクを展開する。
    マスクは元画像と同じ大きさで作る。輪郭ファイルの名前に「 2」が付いた重複は、元のファイルと同じ座標であることを確かめて捨てる。
    """
    manifest = out_dir / "manifest.json"
    if manifest.exists():
        return out_dir
    import io

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        roots = {n.split("FundusImages/")[0] for n in names if "/FundusImages/" in n}
        if len(roots) != 1:
            raise RuntimeError(f"PAPILA.zip の構造が想定と異なります: {sorted(roots)}")
        root = roots.pop()
        contours = {n.rsplit("/", 1)[-1]: n for n in names if "/ExpertsSegmentations/Contours/" in n and n.endswith(".txt")}
        for fn, n in contours.items():
            if fn.endswith(" 2.txt"):
                orig = fn.replace(" 2.txt", ".txt")
                a = np.loadtxt(io.BytesIO(zf.read(n)))
                b = np.loadtxt(io.BytesIO(zf.read(contours[orig])))
                if a.shape != b.shape or not np.allclose(a, b):
                    raise RuntimeError(f"PAPILA の重複した輪郭ファイルが元と違います: {fn}")
        diagnosis = _papila_diagnosis(zf, root)
        rows_meta: list[dict] = []
        for n in sorted(x for x in names if x.startswith(f"{root}FundusImages/") and x.lower().endswith(".jpg")):
            iid = Path(n).stem
            m = re.fullmatch(r"(RET\d{3})(OD|OS)", iid)
            if not m:
                raise RuntimeError(f"PAPILA の画像名が想定と異なります: {n}")
            data = zf.read(n)
            w, h = Image.open(io.BytesIO(data)).size
            img_p = out_dir / "images" / f"{iid}.jpg"
            img_p.write_bytes(data)
            meta = {"image_id": iid, "patient_id": m.group(1), "eye": m.group(2),
                    "diagnosis": diagnosis.get(iid), "image_path": str(img_p)}
            for kind in ("disc", "cup"):
                for k in (1, 2):
                    fn = f"{iid}_{kind}_exp{k}.txt"
                    if fn not in contours:
                        raise RuntimeError(f"PAPILA の輪郭ファイルがありません: {fn}")
                    pts = np.loadtxt(io.BytesIO(zf.read(contours[fn])))
                    dst = out_dir / "masks" / f"{iid}_{kind}_exp{k}.png"
                    Image.fromarray(papila_contour_to_mask(pts, (h, w))).save(dst)
                    meta[f"{kind}_exp{k}"] = str(dst)
            rows_meta.append(meta)
    manifest.write_text(json.dumps(rows_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


def scan_papila(papila_dir: Path) -> list[SampleRecord]:
    manifest = papila_dir / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"PAPILA manifest.json が見つかりません: {manifest}")
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    records: list[SampleRecord] = []
    for r in rows:
        records.append(
            SampleRecord(
                dataset="PAPILA",
                split="all",
                image_id=r["image_id"],
                patient_id=r["patient_id"],
                device="Topcon_TRC_NW400",
                image_path=Path(r["image_path"]),
                consensus_disc_path=None,
                consensus_cup_path=None,
                rater_masks={
                    "Exp1": (Path(r["disc_exp1"]), Path(r["cup_exp1"])),
                    "Exp2": (Path(r["disc_exp2"]), Path(r["cup_exp2"])),
                },
                glaucoma_label=r.get("diagnosis"),
            )
        )
    return records


# ---------- PyTorch Dataset ----------
def build_transforms(train: bool, img_size: int = IMG_SIZE, seed: int | None = None) -> A.Compose:
    # albumentations 2.x は独自の乱数生成器を持つため seed を明示しないと再現できない
    if train:
        return A.Compose(
            [
                A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1),
                    rotate=(-15, 15),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ],
            seed=seed,
        )
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class FundusSegDataset(Dataset):
    """REFUGE 学習・検証用（2ch ターゲット: [disc, cup]）。"""

    def __init__(
        self,
        records: list[SampleRecord],
        train: bool = False,
        img_size: int = IMG_SIZE,
        seed: int | None = None,
    ):
        self.records = records
        self.tf = build_transforms(train=train, img_size=img_size, seed=seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img = np.array(Image.open(rec.image_path).convert("RGB"))
        orig_h, orig_w = img.shape[:2]

        if rec.consensus_disc_path is not None and rec.consensus_cup_path is not None:
            invert = rec.consensus_disc_path.suffix.lower() == ".bmp"
            disc, cup = load_disc_cup(rec.consensus_disc_path, rec.consensus_cup_path, invert=invert)
            mask = np.stack([disc.astype(np.uint8), cup.astype(np.uint8)], axis=-1)
            out = self.tf(image=img, mask=mask)
            x = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()
            y = torch.from_numpy(out["mask"].transpose(2, 0, 1)).float()
        else:
            out = self.tf(image=img)
            x = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()
            y = torch.zeros((2, x.shape[1], x.shape[2]), dtype=torch.float32)

        return {
            "image": x,
            "mask": y,
            "image_id": rec.image_id,
            "orig_h": orig_h,
            "orig_w": orig_w,
        }
