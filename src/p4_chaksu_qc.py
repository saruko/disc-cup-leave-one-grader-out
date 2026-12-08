"""
Chákṣu の評価者別二値マスク（3.0）の品質確認。モデルの評価は一切行わない（計画書 §2.2）。
全画像・全評価者欄（除外する欄も含む）について次を調べる。
- 空白のマスク、元画像と大きさが違うマスク、陥凹が乳頭からはみ出す割合
- 同じ画像で画素単位に同一な評価者欄の組
- 出どころ：各欄が、どの評価者の手描き輪郭（2.0_Doctors_Annotations、元画像に線を描いた画像）と一致するか
  一致度 = 手描き輪郭の線画素のうち、二値マスクの境界から 4 px 以内にある割合。0.9 以上を一致とする。
  Bosch は 2.0 のファイル名（Image101 など）が 1.0（P10_Image1 など）と違うので、縮小画像の差で対応を取る。
出力：results/chaksu_mask_qc.csv（画像 × 欄 × 種類）、results/chaksu_mask_qc_summary.csv
"""
from __future__ import annotations

import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from p4_config import CHAKSU_DEVICES, RESULTS_DIR, data_paths

PROVENANCE_MATCH = 0.9
LINE_DIFF = 120   # 手描き輪郭画像と元画像の RGB 差の和がこれを超える画素を線とみなす
EDGE_TOL_PX = 4
CROP_MARGIN = 80
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _bin(p: Path) -> np.ndarray:
    a = np.asarray(Image.open(p))
    return (a if a.ndim == 2 else a[..., 0]) > 127


def _rgb(src) -> np.ndarray:
    return np.asarray(Image.open(src).convert("RGB"), dtype=np.int16)


def _small(a: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.uint8)).resize((64, 48)), dtype=np.float32)


def raw_contour_index(zf: zipfile.ZipFile) -> dict[tuple[int, str, str], dict[str, str]]:
    """{(評価者番号, 機種, 種類): {ファイル名の stem: zip 内の名前}}"""
    idx: dict[tuple[int, str, str], dict[str, str]] = {}
    for n in zf.namelist():
        if "2.0_Doctors_Annotations/Expert" not in n or n.endswith("/") or "/._" in n or "DS_Store" in n:
            continue
        p = n.split("2.0_Doctors_Annotations/")[1].split("/")
        if len(p) < 4:
            continue
        idx.setdefault((int(p[0].split()[-1]), p[1], p[2].lower()), {})[Path(p[-1]).stem] = n
    return idx


def bosch_name_map(zf: zipfile.ZipFile, raw_idx: dict, orig_dir: Path) -> dict[str, str]:
    """
    2.0 の Bosch のファイル名 stem → 1.0 の画像 stem。1対1でなければ停止する。
    名前が 1.0 にあればそのまま使い（Train）、ないものだけ縮小画像の差で照合する（Test）。
    """
    origs = {p.stem: _small(_rgb(p)) for p in orig_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    stems = sorted({s for (e, d, k), m in raw_idx.items() if d == "Bosch" for s in m})
    src = {}
    for (e, d, k), m in sorted(raw_idx.items()):
        if d == "Bosch":
            for s, n in m.items():
                src.setdefault(s, n)
    out = {s: s for s in stems if s in origs}
    rest = {o: v for o, v in origs.items() if o not in out.values()}
    for s in stems:
        if s in out:
            continue
        sm = _small(_rgb(io.BytesIO(zf.read(src[s]))))
        out[s] = min(rest, key=lambda o: float(np.abs(rest[o] - sm).mean()))
    if len(set(out.values())) != len(out):
        raise RuntimeError("Bosch の 2.0 と 1.0 のファイル名の対応が1対1になりません")
    return out


def provenance_score(line: np.ndarray, mask: np.ndarray) -> float:
    if line.sum() == 0:
        return float("nan")
    edge = mask ^ ndimage.binary_erosion(mask)
    if edge.sum() == 0:
        return 0.0
    dist = ndimage.distance_transform_edt(~edge)
    return float((dist[line] <= EDGE_TOL_PX).mean())


def qc_split(split_dir: Path, zip_path: Path) -> list[dict]:
    split = split_dir.name
    bin_root = split_dir / "3.0_Doctors_Annotations_Binary_OD_OC"
    zf = zipfile.ZipFile(zip_path)
    raw_idx = raw_contour_index(zf)
    rows = []
    for dev in CHAKSU_DEVICES:
        orig_dir = split_dir / "1.0_Original_Fundus_Images" / dev
        name_map = bosch_name_map(zf, raw_idx, orig_dir) if dev == "Bosch" else None
        inv = {v: k for k, v in name_map.items()} if name_map else None
        slots = {}
        for e in range(1, 6):
            for kind in ("Disc", "Cup"):
                d = bin_root / f"Expert {e}" / dev / kind
                slots[(e, kind)] = {p.stem: p for p in d.iterdir()} if d.exists() else {}
        for img in sorted(p for p in orig_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            stem = img.stem
            orig = _rgb(img)
            h, w = orig.shape[:2]
            masks = {k: _bin(v[stem]) for k, v in slots.items() if stem in v}
            # 線の抽出と距離計算は、全マスクを囲む範囲だけで行う
            ys, xs = [], []
            for m in masks.values():
                if m.shape == (h, w) and m.any():
                    yy, xx = np.nonzero(m)
                    ys += [yy.min(), yy.max()]
                    xs += [xx.min(), xx.max()]
            if ys:
                y0, y1 = max(0, min(ys) - CROP_MARGIN), min(h, max(ys) + CROP_MARGIN + 1)
                x0, x1 = max(0, min(xs) - CROP_MARGIN), min(w, max(xs) + CROP_MARGIN + 1)
            else:
                y0, y1, x0, x1 = 0, h, 0, w
            crop = (slice(y0, y1), slice(x0, x1))
            raw_stem = inv.get(stem) if inv is not None else stem
            lines = {}
            for e in range(1, 6):
                for kind in ("Disc", "Cup"):
                    n = raw_idx.get((e, dev, kind.lower()), {}).get(raw_stem) if raw_stem else None
                    if n is None:
                        continue
                    ov = _rgb(io.BytesIO(zf.read(n)))
                    if ov.shape != orig.shape:
                        continue
                    lines[(e, kind)] = (np.abs(ov - orig).sum(axis=2) > LINE_DIFF)[crop]
            for kind in ("Disc", "Cup"):
                same = {e: [] for e in range(1, 6)}
                for a, b in itertools.combinations(range(1, 6), 2):
                    if (a, kind) in masks and (b, kind) in masks and np.array_equal(masks[(a, kind)], masks[(b, kind)]):
                        same[a].append(b)
                        same[b].append(a)
                for e in range(1, 6):
                    m = masks.get((e, kind))
                    row = {"split": split, "device": dev, "image": stem, "slot": f"Expert{e}", "kind": kind.lower(),
                           "present": m is not None}
                    if m is not None:
                        row["size_ok"] = m.shape == (h, w)
                        row["empty"] = not m.any()
                        if kind == "Cup" and (e, "Disc") in masks and masks[(e, "Disc")].shape == m.shape and m.any():
                            row["cup_outside_disc_frac"] = float((m & ~masks[(e, "Disc")]).sum() / m.sum())
                        row["identical_to"] = ";".join(f"Expert{x}" for x in same[e])
                        scores = {}
                        if row["size_ok"]:
                            mc = m[crop]
                            for (re_, k2), line in lines.items():
                                if k2 == kind:
                                    scores[re_] = provenance_score(line, mc)
                        for re_ in range(1, 6):
                            row[f"prov_raw_Expert{re_}"] = scores.get(re_, float("nan"))
                        best = [re_ for re_, s in scores.items() if s >= PROVENANCE_MATCH]
                        row["matches_raw"] = ";".join(f"Expert{x}" for x in sorted(best))
                    rows.append(row)
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    p = df[df["present"]].copy()
    p["own_match"] = [s in str(m).split(";") for s, m in zip(p["slot"], p["matches_raw"].fillna(""))]
    cols = [f"prov_raw_Expert{e}" for e in range(1, 6)]
    p["has_raw"] = p[cols].notna().any(axis=1)
    # 本人の手描き輪郭の一致度が、全評価者の輪郭の中で最大か（同点を含む）
    own = np.array([r.get(f"prov_raw_{s}", np.nan) for s, (_, r) in zip(p["slot"], p[cols].iterrows())], dtype=float)
    p["own_score"] = own
    p["own_is_best"] = np.isfinite(own) & (own >= p[cols].max(axis=1).to_numpy())
    g = p.groupby(["device", "slot", "kind"])
    out = g.agg(
        n=("image", "size"),
        n_empty=("empty", "sum"),
        n_size_mismatch=("size_ok", lambda s: int((~s.astype(bool)).sum())),
        n_identical_to_other_slot=("identical_to", lambda s: int((s.fillna("") != "").sum())),
        n_with_raw_contour=("has_raw", "sum"),
        n_matches_own_raw=("own_match", "sum"),
        n_own_raw_is_best=("own_is_best", "sum"),
        median_own_score=("own_score", "median"),
        max_cup_outside_disc_frac=("cup_outside_disc_frac", "max"),
    ).reset_index()
    return out


def main() -> None:
    import sys

    if "--summary-only" in sys.argv:
        # 既存の results/chaksu_mask_qc.csv から要約だけ作り直す
        s = summarize(pd.read_csv(RESULTS_DIR / "chaksu_mask_qc.csv"))
        s.to_csv(RESULTS_DIR / "chaksu_mask_qc_summary.csv", index=False)
        print(s.to_string())
        return
    paths = data_paths()
    proc = paths["processed"] / "chaksu"
    rows = []
    for split in ("Train", "Test"):
        rows += qc_split(proc / split, paths["raw_chaksu"] / f"{split}.zip")
        print(f"[qc] {split} 完了", flush=True)
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "chaksu_mask_qc.csv", index=False)
    s = summarize(df)
    s.to_csv(RESULTS_DIR / "chaksu_mask_qc_summary.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
