"""
モデル構築：
- M1: UNetDiscCup (ResNet-34 + U-Net, 2ch: disc, cup)
- M3a/M3b: RETFoundUNETR (ViT-L/16 MAE + UNETR型マルチスケールデコーダ、凍結 / LoRA)
- M4a/M4b: MedSAM2Predictor (MedSAM2_latest.pt、自動枠 / オラクル枠)
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RETFOUND_LORA_RE = r".*blocks\.\d+\.attn\.(qkv|proj)"
RETFOUND_TAP_LAYERS = (5, 11, 17, 23)  # 0-indexed: block 6, 12, 18, 24


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------- M1: U-Net ----------
class UNetDiscCup(nn.Module):
    """ResNet-34 エンコーダ + U-Net デコーダ。出力 (B, 2, H, W) = [disc_logit, cup_logit]。"""

    def __init__(self, encoder_weights: str | None = "imagenet"):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.net = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------- M3a / M3b: RETFound + UNETR デコーダ ----------
def interpolate_pos_embed(pos_embed: torch.Tensor, target_grid: int) -> torch.Tensor:
    """MAE ViT の pos_embed (1, 1 + G*G, D) を target_grid x target_grid へ bicubic 補間する。"""
    cls_tok = pos_embed[:, :1, :]
    patch_tok = pos_embed[:, 1:, :]
    n_tok = patch_tok.shape[1]
    orig_grid = int(round(math.sqrt(n_tok)))
    if orig_grid * orig_grid != n_tok:
        raise ValueError(f"pos_embed のパッチ数 {n_tok} が平方数ではありません")
    if orig_grid == target_grid:
        return pos_embed
    d = patch_tok.shape[2]
    grid = patch_tok.reshape(1, orig_grid, orig_grid, d).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
    patch_new = grid.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, d)
    return torch.cat([cls_tok, patch_new], dim=1)


def load_retfound_weights(vit: nn.Module, ckpt_path: Path) -> None:
    """RETFound_mae_natureCFP.pth を timm ViT-L/16 へ読み込み、エンコーダ全キー一致を確認する。"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    # MAE デコーダ専用キーを除外
    enc_sd = {
        k: v
        for k, v in sd.items()
        if not k.startswith("decoder_") and k != "mask_token"
    }
    if "pos_embed" in enc_sd:
        target_grid = vit.patch_embed.grid_size[0]
        enc_sd["pos_embed"] = interpolate_pos_embed(enc_sd["pos_embed"], target_grid)

    missing, unexpected = vit.load_state_dict(enc_sd, strict=False)
    # head / fc_norm 以外の欠損があればエラー
    bad_missing = [k for k in missing if not k.startswith(("head.", "fc_norm."))]
    if bad_missing:
        raise RuntimeError(f"RETFound エンコーダ重みの欠損キー: {bad_missing[:8]}")
    # 不要キー（fc_norm 等）のみ許容
    bad_unexpected = [k for k in unexpected if not k.startswith(("head.", "fc_norm."))]
    if bad_unexpected:
        raise RuntimeError(f"RETFound エンコーダ重みの想定外キー: {bad_unexpected[:8]}")


def inject_lora_strict(
    model: nn.Module,
    target_re: str,
    n_expected: int,
    probe_fn,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
) -> nn.Module:
    """LoRA を注入し、対象層数および注入直後（B=0）の出力一致を厳密検証する。"""
    from peft import LoraConfig, inject_adapter_in_model

    hits = [n for n, _ in model.named_modules() if re.fullmatch(target_re, n)]
    if len(hits) != n_expected:
        raise RuntimeError(f"LoRA 対象層数が {len(hits)}（期待 {n_expected}）: {hits[:4]}")

    model.eval()
    with torch.no_grad():
        before = probe_fn(model)

    for p in model.parameters():
        p.requires_grad_(False)

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", target_modules=target_re)
    model = inject_adapter_in_model(cfg, model)

    n_lora = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A"))
    if n_lora != n_expected:
        raise RuntimeError(f"注入された LoRA 層数が {n_lora}（期待 {n_expected}）")

    with torch.no_grad():
        after = probe_fn(model)
    if not torch.allclose(before, after, atol=1e-5, rtol=1e-4):
        diff = float((before - after).abs().max())
        raise RuntimeError(f"LoRA 注入直後の出力が一致しません（最大差 {diff:.3g}）")

    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n)
    return model


class _UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _make_deconv_skip(cin: int, cout: int, n_ups: int) -> nn.Sequential:
    """ViT 中間特徴（1/16 解像度）を 2^n_ups 倍に段階アップサンプリングして UNETR スキップ特徴を作る。"""
    layers: list[nn.Module] = []
    c = cin
    for _ in range(n_ups):
        layers += [
            nn.ConvTranspose2d(c, cout, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.GELU(),
        ]
        c = cout
    return nn.Sequential(*layers)


class RETFoundUNETR(nn.Module):
    """
    RETFound (ViT-Large/16, img_size=512) の中間4層（block 6/12/18/24）から
    UNETR 型マルチスケールデコーダで 2ch（disc, cup）を予測する。
    mode: "frozen"（エンコーダ凍結）または "lora"（エンコーダに LoRA 注入）。
    """

    def __init__(
        self,
        mode: str = "frozen",
        ckpt_path: Path | None = None,
        img_size: int = 512,
        vit_name: str = "vit_large_patch16_224",
        tap_layers: tuple[int, ...] = RETFOUND_TAP_LAYERS,
    ):
        super().__init__()
        import timm

        if mode not in ("frozen", "lora"):
            raise ValueError(f"mode は 'frozen' または 'lora' のみ: {mode}")

        self.mode = mode
        self.img_size = img_size
        self.tap_layers = tuple(tap_layers)

        vit = timm.create_model(vit_name, pretrained=False, img_size=img_size, num_classes=0, global_pool="")
        if ckpt_path is not None:
            load_retfound_weights(vit, Path(ckpt_path))

        self.patch_size = vit.patch_embed.patch_size[0]
        self.embed_dim = vit.embed_dim
        self.n_prefix = getattr(vit, "num_prefix_tokens", 1)

        if mode == "frozen":
            for p in vit.parameters():
                p.requires_grad_(False)
            self.encoder = vit
        else:
            n_blocks = len(vit.blocks)
            g = torch.Generator().manual_seed(0)
            x0 = torch.randn(1, 3, img_size, img_size, generator=g)
            self.encoder = inject_lora_strict(
                vit,
                RETFOUND_LORA_RE,
                n_expected=2 * n_blocks,
                probe_fn=lambda m: self._extract_taps(m, x0)[-1],
            )

        # UNETR 型マルチスケールデコーダ（Hatamizadeh et al. 準拠）：
        # z3 (block 24, 1/16) を最深部とし、z2 (1/8)・z1 (1/4)・z0 (1/2)・原画像ステム (1/1) をスキップ結合する
        if len(self.tap_layers) != 4:
            raise ValueError(f"tap_layers は 4 層を指定してください: {self.tap_layers}")
        d = self.embed_dim
        self.img_stem = _ConvBlock(3, 32)                     # 1/1 スキップ
        self.skip_z0 = _make_deconv_skip(d, 64, n_ups=3)      # 1/16 -> 1/2
        self.skip_z1 = _make_deconv_skip(d, 128, n_ups=2)     # 1/16 -> 1/4
        self.skip_z2 = _make_deconv_skip(d, 256, n_ups=1)     # 1/16 -> 1/8
        self.bottleneck = _ConvBlock(d, 256)                  # 1/16

        self.up1 = nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(256 + 256, 256)                # 1/8
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(128 + 128, 128)                # 1/4
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = _ConvBlock(64 + 64, 64)                   # 1/2
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec4 = _ConvBlock(32 + 32, 32)                   # 1/1
        self.head = nn.Conv2d(32, 2, kernel_size=1)

    def _extract_taps(self, vit: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
        feats = vit.forward_intermediates(
            x,
            indices=list(self.tap_layers),
            return_prefix_tokens=False,
            intermediates_only=True,
        )
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z0, z1, z2, z3 = self._extract_taps(self.encoder, x)
        s_img = self.img_stem(x)
        s0 = self.skip_z0(z0)
        s1 = self.skip_z1(z1)
        s2 = self.skip_z2(z2)

        h = self.bottleneck(z3)
        h = self.dec1(torch.cat([self.up1(h), s2], dim=1))
        h = self.dec2(torch.cat([self.up2(h), s1], dim=1))
        h = self.dec3(torch.cat([self.up3(h), s0], dim=1))
        u4 = self.up4(h)
        if u4.shape[2:] != s_img.shape[2:]:
            u4 = F.interpolate(u4, size=s_img.shape[2:], mode="bilinear", align_corners=False)
        h = self.dec4(torch.cat([u4, s_img], dim=1))
        return self.head(h)


# ---------- M4a / M4b: MedSAM2 プロンプト生成・推論 ----------
def bbox_from_mask(mask: np.ndarray, pad_frac: float = 0.05) -> np.ndarray | None:
    """2値マスクから [x0, y0, x1, y1] 外接矩形を算出する（空なら None）。"""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    h, w = m.shape
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw = x1 - x0 + 1.0
    bh = y1 - y0 + 1.0
    x0 = max(0.0, x0 - bw * pad_frac)
    y0 = max(0.0, y0 - bh * pad_frac)
    x1 = min(float(w - 1), x1 + bw * pad_frac)
    y1 = min(float(h - 1), y1 + bh * pad_frac)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def auto_boxes_from_unet(
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
    pad_frac: float = 0.10,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """U-Net（M1）予測の disc / cup マスクそれぞれから外接矩形（±pad_frac）を算出する。"""
    return bbox_from_mask(disc_mask, pad_frac=pad_frac), bbox_from_mask(cup_mask, pad_frac=pad_frac)


class MedSAM2Predictor:
    """
    MedSAM2_latest.pt (SAM2.1 Hiera-Tiny, 入力 512) の 2D 枠プロンプト推論ラッパー。
    設定ファイルは公式 MedSAM2 リポジトリ（bowang-lab/MedSAM2）同梱の sam2 パッケージにある
    p4_config.MEDSAM2_CONFIG を使う（facebookresearch/sam2 には 512 版の設定がない）。
    """

    def __init__(self, ckpt_path: Path, device: str = "cuda"):
        from p4_config import MEDSAM2_CONFIG

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:
            raise ImportError(
                "MedSAM2 の推論には MedSAM2 リポジトリ同梱の `sam2` パッケージが必要です（README 参照）。"
            ) from e

        model = build_sam2(MEDSAM2_CONFIG, str(ckpt_path), device=device)
        self.predictor = SAM2ImagePredictor(model)
        self._hw: tuple[int, int] | None = None

    def set_image(self, image_rgb: np.ndarray) -> None:
        """画像埋め込みを1回だけ計算する（同じ画像に複数の枠を与えるとき用）。"""
        self._hw = image_rgb.shape[:2]
        self.predictor.set_image(image_rgb)

    @torch.inference_mode()
    def predict_boxes(
        self,
        disc_box: np.ndarray | None,
        cup_box: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """set_image 済みの画像に枠プロンプトを与え、2値マスク (disc, cup) を予測する。枠が None なら空マスク。"""
        if self._hw is None:
            raise RuntimeError("先に set_image を呼んでください")
        h, w = self._hw

        def _pred_one(box: np.ndarray | None) -> np.ndarray:
            if box is None:
                return np.zeros((h, w), dtype=bool)
            masks, scores, _ = self.predictor.predict(box=box[None, :], multimask_output=False)
            return masks[0].astype(bool)

        disc = _pred_one(disc_box)
        cup = _pred_one(cup_box)
        return (disc | cup), cup

    def predict_disc_cup(
        self,
        image_rgb: np.ndarray,
        disc_box: np.ndarray | None,
        cup_box: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """元画像 RGB (H, W, 3) と枠プロンプトから 2値マスク (disc, cup) を予測する。"""
        self.set_image(image_rgb)
        return self.predict_boxes(disc_box, cup_box)
