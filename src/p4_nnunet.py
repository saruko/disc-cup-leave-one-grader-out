"""
M2 (nnU-Net v2): REFUGE Training-400 での 2D 5-fold × 1,000 epoch（フル）学習および推論ラッパー。
3クラス（0=背景, 1=rim, 2=cup）で学習する。
他モデルと条件をそろえるため、画像・ラベルは 512×512 にリサイズして与え（画像は線形補間、ラベルは最近傍）、
推論後は確率（disc = P(rim)+P(cup), cup = P(cup)）を元画像解像度へ線形補間して 0.5 で2値化する。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from p4_config import IMG_SIZE, NNUNET_DATASET_ID, NNUNET_DATASET_NAME, NNUNET_FOLDS, data_paths, require_frozen_plan
from p4_data import load_disc_cup, scan_chaksu, scan_papila, scan_refuge
from p4_metrics import enforce_cup_in_disc
from p4_predict import _resize_mask_to_orig, check_prediction_files


def _nnunet_env(paths: dict[str, Path]) -> dict[str, str]:
    env = os.environ.copy()
    env["nnUNet_raw"] = str(paths["nnunet_raw"])
    env["nnUNet_preprocessed"] = str(paths["nnunet_preprocessed"])
    env["nnUNet_results"] = str(paths["nnunet_results"])
    env.setdefault("nnUNet_n_proc_DA", "8")
    # UTF-8 モードだと nnU-Net が読む hostname の出力（CP932）を復号できず学習開始時に止まる
    env.pop("PYTHONUTF8", None)
    # 仮想環境を有効にせず python.exe を直接呼んだときも nnUNetv2_* のコマンドが見つかるようにする
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def _run_nnunet(cmd: list[str], env: dict[str, str], check: bool = True) -> None:
    """nnUNetv2_* を env の PATH から探して実行する（Windows の CreateProcess は env の PATH を見ないため）。"""
    exe = shutil.which(cmd[0], path=env["PATH"])
    if exe is None:
        raise FileNotFoundError(f"{cmd[0]} が見つかりません（nnU-Net v2 を入れた環境の python で実行する）")
    subprocess.run([exe, *cmd[1:]], env=env, check=check)


def resize_image_to_input(arr: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """他モデル（albumentations Resize, INTER_LINEAR）と同じ 512×512 への画像リサイズ。"""
    return cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)


def resize_label_to_input(lbl: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """ラベルは最近傍補間（albumentations のマスク既定と同じ）。"""
    return cv2.resize(lbl, (img_size, img_size), interpolation=cv2.INTER_NEAREST)


def make_label(disc: np.ndarray, cup: np.ndarray) -> np.ndarray:
    lbl = np.zeros(disc.shape, dtype=np.uint8)
    lbl[disc] = 1
    lbl[cup] = 2
    return lbl


def probs_to_disc_cup(probs: np.ndarray, orig_h: int, orig_w: int) -> tuple[np.ndarray, np.ndarray]:
    """
    nnU-Net の確率（3, [1,] H, W：背景・rim・cup）から元画像解像度の disc / cup を復元する。
    他モデルと同じく、確率を線形補間してから 0.5 で2値化する。
    """
    p = np.asarray(probs, dtype=np.float32)
    p = p.reshape(p.shape[0], p.shape[-2], p.shape[-1])
    disc = _resize_mask_to_orig(p[1] + p[2], orig_h, orig_w)
    cup = _resize_mask_to_orig(p[2], orig_h, orig_w)
    return enforce_cup_in_disc(disc, cup)


def _save_rgb_channels(img_path: Path, out_dir: Path, case_id: str) -> tuple[int, int]:
    """512×512 にリサイズした RGB を nnU-Net 用のチャンネル別 PNG で保存し、元画像の (H, W) を返す。"""
    arr = np.array(Image.open(img_path).convert("RGB"))
    small = resize_image_to_input(arr)
    for ch in range(3):
        Image.fromarray(small[:, :, ch]).save(out_dir / f"{case_id}_{ch:04d}.png")
    return arr.shape[0], arr.shape[1]


def prepare_nnunet() -> None:
    paths = data_paths()
    ref_dir = paths["processed"] / "refuge"
    train_recs = scan_refuge(ref_dir, "Training-400")
    if len(train_recs) != 400:
        raise RuntimeError(f"REFUGE Training-400 枚数異常: {len(train_recs)}")

    ds_dir = paths["nnunet_raw"] / NNUNET_DATASET_NAME
    img_tr = ds_dir / "imagesTr"
    lbl_tr = ds_dir / "labelsTr"
    img_tr.mkdir(parents=True, exist_ok=True)
    lbl_tr.mkdir(parents=True, exist_ok=True)

    for rec in train_recs:
        cid = f"refuge_{rec.image_id}"
        _save_rgb_channels(rec.image_path, img_tr, cid)
        disc, cup = load_disc_cup(rec.consensus_disc_path, rec.consensus_cup_path, invert=True)
        Image.fromarray(resize_label_to_input(make_label(disc, cup))).save(lbl_tr / f"{cid}.png")

    ds_json = {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "rim": 1, "cup": 2},
        "numTraining": len(train_recs),
        "file_ending": ".png",
    }
    (ds_dir / "dataset.json").write_text(json.dumps(ds_json, indent=2), encoding="utf-8")

    env = _nnunet_env(paths)
    _run_nnunet(
        ["nnUNetv2_plan_and_preprocess", "-d", str(NNUNET_DATASET_ID), "-c", "2d", "--verify_dataset_integrity"],
        env=env,
        check=True,
    )


def train_nnunet(folds: list[int]) -> None:
    paths = data_paths()
    env = _nnunet_env(paths)
    for fold in folds:
        ckpt = (
            paths["nnunet_results"]
            / NNUNET_DATASET_NAME
            / "nnUNetTrainer__nnUNetPlans__2d"
            / f"fold_{fold}"
            / "checkpoint_final.pth"
        )
        if ckpt.exists():
            print(f"[nnU-Net] fold {fold} は完了済みのためスキップ: {ckpt}")
            continue
        # 途中で止まった fold は、50 エポックごとに保存される checkpoint_latest.pth から再開する
        resume = (ckpt.parent / "checkpoint_latest.pth").exists()
        print(f"[nnU-Net] fold {fold} (2D 1,000 epoch フル) を{'再開' if resume else '開始'}...")
        _run_nnunet(
            ["nnUNetv2_train", str(NNUNET_DATASET_ID), "2d", str(fold), *(["--c"] if resume else [])],
            env=env,
            check=True,
        )


def predict_nnunet(dataset: str, allow_unfrozen: bool = False) -> None:
    require_frozen_plan(allow_unfrozen=allow_unfrozen)
    paths = data_paths()
    env = _nnunet_env(paths)

    if dataset == "chaksu":
        recs = scan_chaksu(paths["processed"] / "chaksu")
    elif dataset == "refuge_test":
        recs = scan_refuge(paths["processed"] / "refuge", "Test-400")
    elif dataset == "papila":
        recs = scan_papila(paths["processed"] / "papila")
    else:
        raise ValueError(dataset)

    in_dir = paths["root"] / "nnunet" / f"inputs_{dataset}"
    raw_out = paths["root"] / "nnunet" / f"out_{dataset}"
    in_dir.mkdir(parents=True, exist_ok=True)
    raw_out.mkdir(parents=True, exist_ok=True)

    orig_hw: dict[str, tuple[int, int]] = {}
    for rec in recs:
        orig_hw[rec.image_id] = _save_rgb_channels(rec.image_path, in_dir, rec.image_id)

    _run_nnunet(
        [
            "nnUNetv2_predict",
            "-i", str(in_dir),
            "-o", str(raw_out),
            "-d", str(NNUNET_DATASET_ID),
            "-c", "2d",
            "-f", *[str(f) for f in NNUNET_FOLDS],
            "--save_probabilities",
        ],
        env=env,
        check=True,
    )

    pred_dir = paths["preds"] / dataset / "nnunet"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for rec in recs:
        probs = np.load(raw_out / f"{rec.image_id}.npz")["probabilities"]
        disc, cup = probs_to_disc_cup(probs, *orig_hw[rec.image_id])
        Image.fromarray(disc.astype(np.uint8) * 255).save(pred_dir / f"{rec.image_id}_disc.png")
        Image.fromarray(cup.astype(np.uint8) * 255).save(pred_dir / f"{rec.image_id}_cup.png")
    check_prediction_files(pred_dir, recs)
    print(f"[nnU-Net] {dataset} 予測マスクを保存完了 -> {pred_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "train", "predict"])
    ap.add_argument("--folds", type=int, nargs="+", default=list(NNUNET_FOLDS))
    ap.add_argument("--dataset", choices=["chaksu", "refuge_test", "papila"])
    ap.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()

    if args.action == "prepare":
        prepare_nnunet()
    elif args.action == "train":
        train_nnunet(args.folds)
    else:
        if not args.dataset:
            raise ValueError("--dataset を指定してください")
        predict_nnunet(args.dataset, allow_unfrozen=args.allow_unfrozen)


if __name__ == "__main__":
    main()
