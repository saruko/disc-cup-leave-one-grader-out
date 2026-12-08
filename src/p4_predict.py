"""
検証データセット（Chákṣu / REFUGE Test-400 / PAPILA）に対する推論スクリプト。
実行前に analysis_plan.md の固定（SHA-256 一致）を強制チェックする。
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from p4_config import IMG_SIZE, RESULTS_DIR, SEED, UNET_EPOCHS, UNET_SEEDS, data_paths, require_frozen_plan
from p4_data import FundusSegDataset, SampleRecord, load_rater_disc_cup, scan_chaksu, scan_papila, scan_refuge
from p4_metrics import clean_disc_cup, compute_dice, compute_vcdr, enforce_cup_in_disc, leave_one_out_consensus, majority_fusion
from p4_models import (
    MedSAM2Predictor,
    RETFoundUNETR,
    UNetDiscCup,
    auto_boxes_from_unet,
    bbox_from_mask,
)


PackedMask = tuple[np.ndarray, tuple[int, int]]


def pack_mask(m: np.ndarray) -> PackedMask:
    """bool マスクを 1 画素 1 ビットに詰める（元の形と一緒に返す）。"""
    m = np.asarray(m, dtype=np.bool_)
    return np.packbits(m, axis=None), (int(m.shape[0]), int(m.shape[1]))


def unpack_mask(p: PackedMask) -> np.ndarray:
    bits, (h, w) = p
    return np.unpackbits(bits, count=h * w).reshape(h, w).astype(np.bool_)


def load_records(dataset: str, paths: dict) -> list[SampleRecord]:
    if dataset == "chaksu":
        return scan_chaksu(paths["processed"] / "chaksu")
    if dataset == "refuge_test":
        return scan_refuge(paths["processed"] / "refuge", "Test-400")
    if dataset == "papila":
        return scan_papila(paths["processed"] / "papila")
    raise ValueError(dataset)


def checkpoint_dir(paths: dict, model: str, seed: int = SEED):
    """学習済みチェックポイントの置き場所（モデル名/シード別）。"""
    return paths["checkpoints"] / model / f"seed{seed}"


def check_prediction_files(pred_dir, recs: list[SampleRecord], per_grader: bool = False) -> None:
    """
    全画像の予測ファイル（{image_id}_disc.png / _cup.png）がそろっているかを確かめ、欠落があれば停止する。
    per_grader=True では抜いた評価者ごとのサブフォルダ（{g}/）を確かめる。
    """
    expected: list = []
    for rec in recs:
        dirs = [pred_dir / g for g in sorted(rec.rater_masks)] if per_grader else [pred_dir]
        for d in dirs:
            expected += [d / f"{rec.image_id}_disc.png", d / f"{rec.image_id}_cup.png"]
    missing = [str(x) for x in expected if not x.exists()]
    if missing:
        raise FileNotFoundError(
            f"予測ファイルが {len(missing)}/{len(expected)} 件欠落しています（{pred_dir}）: {missing[:5]}"
        )


def _resize_mask_to_orig(prob_map: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    resized = cv2.resize(prob_map.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return resized >= 0.5


@torch.inference_mode()
def predict_torch_model(model: torch.nn.Module, recs: list[SampleRecord], out_dir, device: torch.device) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = FundusSegDataset(recs, train=False, img_size=IMG_SIZE)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
    model.eval().to(device)

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(x)).float().cpu().numpy()
        for i in range(probs.shape[0]):
            iid = batch["image_id"][i]
            oh = int(batch["orig_h"][i])
            ow = int(batch["orig_w"][i])
            disc = _resize_mask_to_orig(probs[i, 0], oh, ow)
            cup = _resize_mask_to_orig(probs[i, 1], oh, ow)
            disc, cup = enforce_cup_in_disc(disc, cup)
            Image.fromarray(disc.astype(np.uint8) * 255).save(out_dir / f"{iid}_disc.png")
            Image.fromarray(cup.astype(np.uint8) * 255).save(out_dir / f"{iid}_cup.png")
    check_prediction_files(out_dir, recs)


# H3a の後処理（元解像度への拡大・整形・Dice・vCDR）は CPU が律速なので、画像ごとに別プロセスで計算する。
# 結果は直列で計算した場合と同じ。順序も入力どおりに保つ。
H3A_WORKERS = max(1, min(16, (os.cpu_count() or 1) - 4))


def _h3a_consensus_one(rec: SampleRecord) -> tuple[str, tuple[PackedMask, PackedMask, float], dict[str, float]]:
    """全評価者合議マスク（詰めた形）とその vCDR、評価者 g ごとの C_{-g} の vCDR。"""
    loaded = {r: load_rater_disc_cup(dp, cp) for r, (dp, cp) in sorted(rec.rater_masks.items())}
    cd, cc = clean_disc_cup(
        majority_fusion([d for d, _ in loaded.values()]), majority_fusion([c for _, c in loaded.values()])
    )
    logo = {g: compute_vcdr(*leave_one_out_consensus(loaded, g)) for g in loaded}
    return rec.image_id, (pack_mask(cd), pack_mask(cc), compute_vcdr(cd, cc)), logo


def _h3a_postprocess_one(args: tuple) -> dict[str, float]:
    """1 枚分の予測確率から、整形後と整形前の Dice・vCDR を計算する。"""
    prob_d, prob_c, oh, ow, td_packed, tc_packed = args
    pd = _resize_mask_to_orig(prob_d, oh, ow)
    pc = _resize_mask_to_orig(prob_c, oh, ow)
    # 主解析は整形した予測（計画書 §4.1）。*_raw 列は整形しない予測（感度分析）
    pd_raw, pc_raw = enforce_cup_in_disc(pd, pc)
    pd, pc = clean_disc_cup(pd, pc)
    td, tc = unpack_mask(td_packed), unpack_mask(tc_packed)
    return {
        "dice_disc": compute_dice(pd, td),
        "dice_cup": compute_dice(pc, tc),
        "dice_disc_raw": compute_dice(pd_raw, td),
        "dice_cup_raw": compute_dice(pc_raw, tc),
        "vcdr_pred": compute_vcdr(pd, pc),
        "vcdr_pred_raw": compute_vcdr(pd_raw, pc_raw),
    }


@torch.inference_mode()
def predict_unet_all_epochs(recs: list[SampleRecord], dataset: str, paths: dict, device: torch.device) -> None:
    """
    H3a 用：U-Net の3シード × 全 40 エポックのチェックポイントで推論し、
    全評価者合議に対する Dice_disc, Dice_cup と、vCDR を直接 CSV へ書き出す。
    LoA の基準は LOGO とするため、評価者 g ごとの C_{-g} の vCDR を `vcdr_logo_{g}` 列に書く
    （g が評価していない画像は NaN）。
    vCDR が NaN（disc 空）の行もそのまま残し、統計側で補完・除外する。
    """
    # 全評価者合議マスクと C_{-g} の vCDR を事前計算（元画像解像度）。
    # 合議マスクは全画像分を保持するため、1 画素 1 ビットに詰めてメモリを 1/8 にする。
    consensus_cache: dict[str, tuple[PackedMask, PackedMask, float]] = {}
    logo_cache: dict[str, dict[str, float]] = {}
    pool = ProcessPoolExecutor(max_workers=H3A_WORKERS)
    for iid, cons, logo in pool.map(_h3a_consensus_one, recs, chunksize=4):
        consensus_cache[iid] = cons
        logo_cache[iid] = logo
    graders = sorted({g for v in logo_cache.values() for g in v})

    ds = FundusSegDataset(recs, train=False, img_size=IMG_SIZE)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    model = UNetDiscCup(encoder_weights=None).to(device)
    rec_by_id = {r.image_id: r for r in recs}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / f"h3a_per_image_{dataset}.csv"
    with pool, open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "seed", "epoch", "image_id", "patient_id", "device",
                "dice_disc", "dice_cup", "dice_mean", "vcdr_pred", "vcdr_ref",
                *[f"vcdr_logo_{g}" for g in graders],
                "dice_disc_raw", "dice_cup_raw", "dice_mean_raw", "vcdr_pred_raw",
            ],
        )
        w.writeheader()
        for seed in UNET_SEEDS:
            for ep in range(1, UNET_EPOCHS + 1):
                ckpt_path = checkpoint_dir(paths, "unet", seed) / f"epoch_{ep:02d}.pt"
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model"])
                model.eval()
                n_rows = 0
                for batch in loader:
                    x = batch["image"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        probs = torch.sigmoid(model(x)).float().cpu().numpy()
                    ids = list(batch["image_id"])
                    jobs = [
                        (
                            probs[i, 0], probs[i, 1], int(batch["orig_h"][i]), int(batch["orig_w"][i]),
                            consensus_cache[iid][0], consensus_cache[iid][1],
                        )
                        for i, iid in enumerate(ids)
                    ]
                    for iid, r in zip(ids, pool.map(_h3a_postprocess_one, jobs)):
                        vref = consensus_cache[iid][2]
                        dd, dc, dd_raw, dc_raw = r["dice_disc"], r["dice_cup"], r["dice_disc_raw"], r["dice_cup_raw"]
                        n_rows += 1
                        w.writerow(
                            {
                                "seed": seed,
                                "epoch": ep,
                                "image_id": iid,
                                "patient_id": rec_by_id[iid].patient_id or "",
                                "device": rec_by_id[iid].device,
                                "dice_disc": dd,
                                "dice_cup": dc,
                                "dice_mean": 0.5 * (dd + dc),
                                "vcdr_pred": r["vcdr_pred"],
                                "vcdr_ref": vref,
                                **{
                                    f"vcdr_logo_{g}": logo_cache[iid].get(g, float("nan"))
                                    for g in graders
                                },
                                "dice_disc_raw": dd_raw,
                                "dice_cup_raw": dc_raw,
                                "dice_mean_raw": 0.5 * (dd_raw + dc_raw),
                                "vcdr_pred_raw": r["vcdr_pred_raw"],
                            }
                        )
                if n_rows != len(recs):
                    raise RuntimeError(f"[H3a] seed {seed} epoch {ep}: 予測 {n_rows} 件 != 画像 {len(recs)} 件")
                print(f"[H3a {dataset}] seed {seed} epoch {ep:02d}/{UNET_EPOCHS} done", flush=True)
    print(f"Wrote {out_csv}")


def oracle_boxes(loaded: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, tuple]:
    """
    オラクル枠：抜いた評価者 g ごとに、C_{-g}（g を含まない合議）の disc / cup 外接矩形（±5%）を返す。
    g の輪郭が枠に入らないようにし、評価で使う C_{-g} と同じ合議から作る。
    """
    out = {}
    for g in sorted(loaded):
        cd, cc = leave_one_out_consensus(loaded, g, majority_fusion)
        out[g] = (bbox_from_mask(cd, pad_frac=0.05), bbox_from_mask(cc, pad_frac=0.05))
    return out


def predict_medsam2(recs: list[SampleRecord], dataset: str, mode: str, paths: dict) -> None:
    """
    MedSAM2 推論（mode='auto': U-Net best 予測枠 / mode='oracle': 抜いた評価者ごとの C_{-g} 正解枠）。
    oracle の出力は preds/{dataset}/medsam2_oracle/{g}/ に評価者別に保存する。
    """
    predictor = MedSAM2Predictor(paths["medsam2_ckpt"], device="cuda" if torch.cuda.is_available() else "cpu")
    out_dir = paths["preds"] / dataset / f"medsam2_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    unet_dir = paths["preds"] / dataset / "unet_best"
    if mode == "auto":
        check_prediction_files(unet_dir, recs)

    n_no_box = 0
    for rec in recs:
        img = np.array(Image.open(rec.image_path).convert("RGB"))
        if mode == "auto":
            d_auto = np.array(Image.open(unet_dir / f"{rec.image_id}_disc.png")) > 127
            c_auto = np.array(Image.open(unet_dir / f"{rec.image_id}_cup.png")) > 127
            # 枠は整形した U-Net の予測から作る（離れた小片で枠が広がらないように。計画書 §4.1）
            d_auto, c_auto = clean_disc_cup(d_auto, c_auto)
            disc_box, cup_box = auto_boxes_from_unet(d_auto, c_auto, pad_frac=0.10)
            # U-Net の disc または cup が空なら該当枠なし（空マスクを保存し、評価側で「失敗」として補完する）
            n_no_box += int(disc_box is None or cup_box is None)
            pd, pc = predictor.predict_disc_cup(img, disc_box, cup_box)
            Image.fromarray(pd.astype(np.uint8) * 255).save(out_dir / f"{rec.image_id}_disc.png")
            Image.fromarray(pc.astype(np.uint8) * 255).save(out_dir / f"{rec.image_id}_cup.png")
        else:
            loaded = {r: load_rater_disc_cup(dp, cp) for r, (dp, cp) in sorted(rec.rater_masks.items())}
            predictor.set_image(img)
            for g, (disc_box, cup_box) in oracle_boxes(loaded).items():
                gdir = out_dir / g
                gdir.mkdir(parents=True, exist_ok=True)
                pd, pc = predictor.predict_boxes(disc_box, cup_box)
                Image.fromarray(pd.astype(np.uint8) * 255).save(gdir / f"{rec.image_id}_disc.png")
                Image.fromarray(pc.astype(np.uint8) * 255).save(gdir / f"{rec.image_id}_cup.png")
    check_prediction_files(out_dir, recs, per_grader=(mode == "oracle"))
    if mode == "auto":
        print(f"[MedSAM2 auto] U-Net disc が空で枠なし（失敗扱い）: {n_no_box} 件")
    print(f"[MedSAM2 {mode}] {dataset} done -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        choices=["unet_all", "unet_best", "retfound_frozen", "retfound_lora", "retfound_lora_orig",
                 "medsam2_auto", "medsam2_oracle"],
    )
    ap.add_argument("--dataset", required=True, choices=["chaksu", "refuge_test", "papila"])
    ap.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()

    require_frozen_plan(allow_unfrozen=args.allow_unfrozen)
    paths = data_paths()
    recs = load_records(args.dataset, paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "unet_all":
        predict_unet_all_epochs(recs, args.dataset, paths, device)
    elif args.model == "unet_best":
        m = UNetDiscCup(encoder_weights=None)
        # 主解析は基準シードの Validation-400 Dice 最良（best.pt）
        ckpt = torch.load(checkpoint_dir(paths, "unet") / "best.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model"])
        predict_torch_model(m, recs, paths["preds"] / args.dataset / "unet_best", device)
    elif args.model in ("retfound_frozen", "retfound_lora", "retfound_lora_orig"):
        mode = "frozen" if args.model == "retfound_frozen" else "lora"
        m = RETFoundUNETR(mode=mode, ckpt_path=None, img_size=IMG_SIZE)
        ckpt = torch.load(checkpoint_dir(paths, args.model) / "best.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model"])
        predict_torch_model(m, recs, paths["preds"] / args.dataset / args.model, device)
    elif args.model == "medsam2_auto":
        predict_medsam2(recs, args.dataset, "auto", paths)
    elif args.model == "medsam2_oracle":
        predict_medsam2(recs, args.dataset, "oracle", paths)


if __name__ == "__main__":
    main()
