"""
事後的記述：眼底画像の明るさ（PAPILA が学習画像より暗い）と、U-Net の乳頭 Dice の関係。
明るさ＝視野内（グレースケール>10）の 8bit グレースケール（PIL convert("L")）の平均。
U-Net の Dice＝per_image_metrics_<dataset>.csv の model=="unet_best" かつ logo_grader が空の行
（全評価者の合議に対する値）。
実行：リポジトリ plan4 直下で PLAN4_DATA=E:/research_data/plan4 PYTHONUTF8=1 python src/posthoc_brightness.py
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

os.environ.setdefault("PLAN4_DATA", r"E:\research_data\plan4")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_config import RESULTS_DIR, data_paths  # noqa: E402
from p4_data import scan_chaksu, scan_papila, scan_refuge  # noqa: E402

FOV_THR = 10


def brightness(path):
    g = np.asarray(Image.open(path).convert("L"))
    m = g > FOV_THR
    return float(g[m].mean()) if m.any() else float("nan")


def main():
    P = data_paths()["processed"]
    recs = []  # (dataset_label, device, image_id, path, analysed_list_or_None)
    for split, lab in [("Training-400", "REFUGE_train"), ("Validation-400", "REFUGE_val")]:
        for r in scan_refuge(P / "refuge", split, excluded_images=frozenset()):
            recs.append((lab, r.device, r.image_id, r.image_path))
    pm = {}
    for ds in ["refuge_test", "chaksu", "papila"]:
        pm[ds] = pd.read_csv(RESULTS_DIR / f"per_image_metrics_{ds}.csv", keep_default_na=False, dtype={"image_id": str})
    allpaths = {}
    for r in scan_refuge(P / "refuge", "Test-400", excluded_images=frozenset()):
        allpaths[("REFUGE", r.image_id)] = r.image_path
    for r in scan_chaksu(P / "chaksu", excluded_images=set()):
        allpaths[("Chaksu", r.image_id)] = r.image_path
    for r in scan_papila(P / "papila"):
        allpaths[("PAPILA", r.image_id)] = r.image_path
    for ds, df in pm.items():
        u = df[(df.model == "unet_best") & (df.logo_grader == "")]
        for _, row in u.iterrows():
            recs.append((f"{row.dataset}_test" if row.dataset == "REFUGE" else row.dataset, row.device,
                         row.image_id, allpaths[(row.dataset, row.image_id)]))
    with Pool(6) as pool:
        b = pool.map(brightness, [r[3] for r in recs], chunksize=8)
    d = pd.DataFrame([r[:3] for r in recs], columns=["dataset", "device", "image_id"])
    d["brightness"] = b
    # U-Net 指標を結合（学習側 REFUGE では U-Net 評価なし）
    uni = pd.concat([df[(df.model == "unet_best") & (df.logo_grader == "")] for df in pm.values()])
    uni = uni[["image_id", "device", "dice_disc", "model_failed"]]
    d = d.merge(uni, on=["image_id", "device"], how="left")
    assert d.brightness.notna().all()

    def agg(g):
        q = g.brightness.quantile([.25, .5, .75])
        return pd.Series({"n": len(g), "median": q[.5], "q1": q[.25], "q3": q[.75]})
    t = d.groupby(["dataset", "device"]).apply(agg, include_groups=False).reset_index()
    t.to_csv(RESULTS_DIR / "posthoc_brightness_by_dataset.csv", index=False, encoding="utf-8-sig")

    p = d[d.dataset == "PAPILA"].copy()
    p["quartile"] = pd.qcut(p.brightness, 4, labels=["Q1_darkest", "Q2", "Q3", "Q4_brightest"])
    p["failed"] = p.model_failed.astype(str).str.lower().eq("true")
    qt = p.groupby("quartile", observed=True).agg(
        n=("image_id", "size"), brightness_min=("brightness", "min"), brightness_max=("brightness", "max"),
        median_brightness=("brightness", "median"), median_unet_disc_dice=("dice_disc", "median"),
        n_unet_failed=("failed", "sum")).reset_index()
    qt.to_csv(RESULTS_DIR / "posthoc_brightness_papila_quartiles.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    print(qt.to_string(index=False))
    allr = d[d.dataset.str.startswith("REFUGE")]
    print("REFUGE all splits median:", allr.brightness.median())


if __name__ == "__main__":
    main()
