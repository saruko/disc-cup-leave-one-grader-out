"""
M1 (U-Net 40エポック全保存), M3a (RETFound-Frozen), M3b (RETFound-LoRA) の学習スクリプト。
学習データ：REFUGE Training-400、検証データ：REFUGE Validation-400。
"""
from __future__ import annotations

import argparse
import csv
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from p4_config import IMG_SIZE, RESULTS_DIR, RETFOUND_EPOCHS, SEED, UNET_EPOCHS, data_paths
from p4_data import FundusSegDataset, scan_refuge
from p4_metrics import compute_dice, compute_vcdr
from p4_models import RETFoundUNETR, UNetDiscCup, n_trainable

# M3b のデコーダの学習率（M3a と同じ）。計画書 §9、2026-12-04 の逸脱
RETFOUND_DECODER_LR = 3e-4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """
    DataLoader の worker_init_fn。torch が worker ごとに与える種（generator 由来でエポックごとに変わる）から
    random・numpy・albumentations の乱数を設定する。
    """
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "tf"):
        info.dataset.tf.set_random_seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def bce_soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_loss = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return 0.5 * bce + 0.5 * dice_loss


@torch.inference_mode()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    d_discs, d_cups, v_errs = [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        preds = (torch.sigmoid(logits).float().cpu().numpy() >= 0.5)
        for i in range(preds.shape[0]):
            pd, pc = preds[i, 0], preds[i, 1]
            pd = pd | pc
            td, tc = y[i, 0] > 0.5, y[i, 1] > 0.5
            d_discs.append(compute_dice(pd, td))
            d_cups.append(compute_dice(pc, tc))
            vp = compute_vcdr(pd, pc)
            vt = compute_vcdr(td, tc)
            if np.isfinite(vp) and np.isfinite(vt):
                v_errs.append(abs(vp - vt))
    dd = float(np.mean(d_discs))
    dc = float(np.mean(d_cups))
    return {
        "val_dice_disc": dd,
        "val_dice_cup": dc,
        "val_dice_mean": 0.5 * (dd + dc),
        "val_vcdr_mae": float(np.mean(v_errs)) if v_errs else float("nan"),
    }


def param_groups(model: nn.Module, model_name: str, lr: float) -> list[dict]:
    """
    学習するパラメータと学習率。retfound_lora は LoRA を lr、デコーダを RETFOUND_DECODER_LR で学習する
    （計画書 §9、2026-12-04）。ほかのモデルは全体を lr で学習する。
    """
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if model_name != "retfound_lora":
        return [{"params": [p for _, p in named], "lr": lr}]
    lora = [p for n, p in named if "lora_" in n]
    dec = [p for n, p in named if "lora_" not in n and not n.startswith("encoder.")]
    if not lora or len(lora) + len(dec) != len(named):
        raise RuntimeError("LoRA とデコーダのパラメータを分けられません")
    return [{"params": dec, "lr": RETFOUND_DECODER_LR}, {"params": lora, "lr": lr}]


def main() -> None:
    ap = argparse.ArgumentParser()
    # retfound_lora_orig は計画どおりの M3b（LoRA・デコーダとも lr=1e-4）。計画書 §9 の感度分析用
    ap.add_argument("--model", required=True, choices=["unet", "retfound_frozen", "retfound_lora", "retfound_lora_orig"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED, help="学習シード（U-Net は UNET_SEEDS の3つで学習する）")
    args = ap.parse_args()

    seed_everything(args.seed)
    paths = data_paths()
    ref_dir = paths["processed"] / "refuge"
    train_recs = scan_refuge(ref_dir, "Training-400")
    val_recs = scan_refuge(ref_dir, "Validation-400")
    if len(train_recs) != 400 or len(val_recs) != 400:
        raise RuntimeError(f"REFUGE 枚数異常: train={len(train_recs)}, val={len(val_recs)}")

    train_ds = FundusSegDataset(train_recs, train=True, img_size=IMG_SIZE, seed=args.seed)
    val_ds = FundusSegDataset(val_recs, train=False, img_size=IMG_SIZE)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=seed_worker, generator=make_generator(args.seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        worker_init_fn=seed_worker, generator=make_generator(args.seed),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model == "unet":
        model: nn.Module = UNetDiscCup(encoder_weights="imagenet")
        lr = 3e-4
        epochs = args.epochs or UNET_EPOCHS
    elif args.model == "retfound_frozen":
        model = RETFoundUNETR(mode="frozen", ckpt_path=paths["retfound_ckpt"], img_size=IMG_SIZE)
        lr = 3e-4
        epochs = args.epochs or RETFOUND_EPOCHS
    else:
        model = RETFoundUNETR(mode="lora", ckpt_path=paths["retfound_ckpt"], img_size=IMG_SIZE)
        lr = 1e-4
        epochs = args.epochs or RETFOUND_EPOCHS

    model.to(device)
    print(f"[{args.model}] device={device}, trainable_params={n_trainable(model):,}, epochs={epochs}")

    opt = torch.optim.AdamW(param_groups(model, args.model, lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ckpt_dir = paths["checkpoints"] / args.model / f"seed{args.seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # H3a は e_Dice（Validation-400 Dice 最良 = best.pt）をこのログから読む
    log_csv = RESULTS_DIR / f"train_log_{args.model}_seed{args.seed}.csv"

    best_dice = -1.0
    rows = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = bce_soft_dice_loss(logits, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
        sched.step()
        train_loss = loss_sum / max(len(train_loader), 1)
        val_m = evaluate_loader(model, val_loader, device)
        sec = time.time() - t0

        row = {"epoch": ep, "train_loss": round(train_loss, 5), **val_m, "sec": round(sec, 1)}
        rows.append(row)
        print(
            f"ep {ep:02d}/{epochs} loss={train_loss:.4f} "
            f"val_disc={val_m['val_dice_disc']:.4f} val_cup={val_m['val_dice_cup']:.4f} "
            f"val_vcdr_mae={val_m['val_vcdr_mae']:.4f} ({sec:.1f}s)"
        )

        # U-Net は H3a のため全 40 エポック保存
        if args.model == "unet":
            torch.save({"epoch": ep, "model": model.state_dict(), **val_m}, ckpt_dir / f"epoch_{ep:02d}.pt")
        if val_m["val_dice_mean"] > best_dice:
            best_dice = val_m["val_dice_mean"]
            torch.save({"epoch": ep, "model": model.state_dict(), **val_m}, ckpt_dir / "best.pt")

    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Done. Best val_dice_mean={best_dice:.4f}. Log -> {log_csv}")


if __name__ == "__main__":
    main()
