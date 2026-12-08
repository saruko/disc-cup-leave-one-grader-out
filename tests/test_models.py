from pathlib import Path
import numpy as np
import pytest
import torch

from p4_models import (
    RETFoundUNETR,
    UNetDiscCup,
    auto_boxes_from_unet,
    bbox_from_mask,
    interpolate_pos_embed,
    n_trainable,
)


def test_unet_forward_shape():
    m = UNetDiscCup(encoder_weights=None)
    x = torch.randn(2, 3, 128, 128)
    y = m(x)
    assert y.shape == (2, 2, 128, 128)


def test_pos_embed_interpolation():
    pe = torch.randn(1, 1 + 14 * 14, 1024)
    out = interpolate_pos_embed(pe, 32)
    assert out.shape == (1, 1 + 32 * 32, 1024)
    assert torch.allclose(out[:, :1, :], pe[:, :1, :])


def test_retfound_unetr_frozen_and_lora_small_vit():
    # 高速検証のため vit_tiny_patch16_224 (depth=12) で frozen / lora の構造・勾配・出力一致を検証
    x = torch.randn(1, 3, 224, 224)
    mf = RETFoundUNETR(mode="frozen", ckpt_path=None, img_size=224, vit_name="vit_tiny_patch16_224", tap_layers=(2, 5, 8, 11))
    assert mf(x).shape == (1, 2, 224, 224)
    assert sum(p.requires_grad for p in mf.encoder.parameters()) == 0
    n_f = n_trainable(mf)

    ml = RETFoundUNETR(mode="lora", ckpt_path=None, img_size=224, vit_name="vit_tiny_patch16_224", tap_layers=(2, 5, 8, 11))
    out = ml(x)
    assert out.shape == (1, 2, 224, 224)
    assert n_trainable(ml) > n_f
    # UNETR マルチスケールスキップ（z0/z1/z2）および原画像ステム（img_stem）のすべてに勾配が流れること
    out.sum().backward()
    for mod in (ml.img_stem, ml.skip_z0, ml.skip_z1, ml.skip_z2, ml.bottleneck):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
    # エンコーダ側で学習可能なのは lora_ パラメータのみ
    enc_train = [n for n, p in ml.encoder.named_parameters() if p.requires_grad]
    assert len(enc_train) > 0 and all("lora_" in n for n in enc_train)


def test_retfound_real_checkpoint_loads_cleanly():
    ckpt = Path(r"E:\research_data\plan4\weights\RETFound_mae_natureCFP.pth")
    if not ckpt.exists():
        pytest.skip("RETFound 重みがローカルに未配置")
    m = RETFoundUNETR(mode="frozen", ckpt_path=ckpt, img_size=512)
    assert m.embed_dim == 1024
    assert sum(p.requires_grad for p in m.encoder.parameters()) == 0


def test_medsam2_box_prompts():
    disc = np.zeros((100, 100), dtype=bool)
    disc[20:60, 30:70] = True
    cup = np.zeros((100, 100), dtype=bool)
    cup[30:50, 40:60] = True
    dbox, cbox = auto_boxes_from_unet(disc, cup, pad_frac=0.1)
    assert dbox is not None and cbox is not None and dbox.shape == (4,)
    assert dbox[0] < 30 and dbox[1] < 20 and dbox[2] > 69 and dbox[3] > 59
    assert cbox[0] < 40 and cbox[1] < 30 and cbox[2] > 59 and cbox[3] > 49
    # cup が空なら cup_box は None
    d2, c2 = auto_boxes_from_unet(disc, np.zeros((100, 100), dtype=bool), pad_frac=0.1)
    assert d2 is not None and c2 is None
    assert bbox_from_mask(np.zeros((50, 50), dtype=bool)) is None


def test_medsam2_uses_512_config_and_box_prompts(monkeypatch):
    """sam2 を偽モジュールに差し替え、MedSAM2 の設定名と枠プロンプトの受け渡しを確かめる。"""
    import sys
    import types

    import p4_config
    from p4_models import MedSAM2Predictor

    calls = {}

    def fake_build_sam2(cfg, ckpt, device="cpu"):
        calls["cfg"] = cfg
        return "model"

    class FakePredictor:
        def __init__(self, model):
            self.n_set = 0

        def set_image(self, img):
            self.n_set += 1
            self.hw = img.shape[:2]

        def predict(self, box, multimask_output=False):
            x0, y0, x1, y1 = [int(v) for v in box[0]]
            m = np.zeros(self.hw, dtype=bool)
            m[y0:y1 + 1, x0:x1 + 1] = True
            return m[None], np.ones(1), None

    build_mod = types.ModuleType("sam2.build_sam")
    build_mod.build_sam2 = fake_build_sam2
    pred_mod = types.ModuleType("sam2.sam2_image_predictor")
    pred_mod.SAM2ImagePredictor = FakePredictor
    monkeypatch.setitem(sys.modules, "sam2", types.ModuleType("sam2"))
    monkeypatch.setitem(sys.modules, "sam2.build_sam", build_mod)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", pred_mod)

    p = MedSAM2Predictor(Path("MedSAM2_latest.pt"), device="cpu")
    assert calls["cfg"] == p4_config.MEDSAM2_CONFIG == "configs/sam2.1_hiera_t512.yaml"
    img = np.zeros((50, 60, 3), dtype=np.uint8)
    p.set_image(img)
    d1, c1 = p.predict_boxes(np.array([10, 10, 40, 40], np.float32), np.array([20, 20, 30, 30], np.float32))
    d2, c2 = p.predict_boxes(np.array([10, 10, 40, 40], np.float32), None)
    assert p.predictor.n_set == 1  # オラクル枠（評価者ごと）でも画像埋め込みは1回
    assert c1.sum() == 121 and c2.sum() == 0 and d1.shape == (50, 60)


def test_nnunet_resize_and_probability_mapping_match_other_models():
    from p4_nnunet import make_label, probs_to_disc_cup, resize_image_to_input, resize_label_to_input
    from p4_predict import _resize_mask_to_orig

    img = np.zeros((300, 200, 3), dtype=np.uint8)
    assert resize_image_to_input(img).shape == (512, 512, 3)
    disc = np.zeros((300, 200), dtype=bool)
    disc[100:200, 50:150] = True
    cup = np.zeros_like(disc)
    cup[130:170, 80:120] = True
    lbl = resize_label_to_input(make_label(disc, cup))
    assert lbl.shape == (512, 512) and set(np.unique(lbl)) == {0, 1, 2}

    # 確率 (3, 1, 512, 512) -> 他モデルと同じ線形補間 + 0.5 で元解像度へ
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], size=(512, 512)).transpose(2, 0, 1)[:, None].astype(np.float32)
    d, c = probs_to_disc_cup(p, 300, 200)
    exp_d = _resize_mask_to_orig(p[1, 0] + p[2, 0], 300, 200)
    exp_c = _resize_mask_to_orig(p[2, 0], 300, 200)
    assert np.array_equal(c, exp_c) and np.array_equal(d, exp_d | exp_c)


def test_param_groups_split_decoder_and_lora_lr():
    """M3b はデコーダを 3e-4、LoRA を 1e-4 で学習する。計画どおりの版は全体を 1e-4（計画書 §9）。"""
    from p4_train import RETFOUND_DECODER_LR, param_groups

    m = RETFoundUNETR(mode="lora", ckpt_path=None, img_size=224, vit_name="vit_tiny_patch16_224", tap_layers=(2, 5, 8, 11))
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    g = param_groups(m, "retfound_lora", 1e-4)
    assert [x["lr"] for x in g] == [RETFOUND_DECODER_LR, 1e-4] and RETFOUND_DECODER_LR == 3e-4
    lora_ids = {id(p) for n, p in m.named_parameters() if "lora_" in n}
    assert all(id(p) in lora_ids for p in g[1]["params"]) and not any(id(p) in lora_ids for p in g[0]["params"])
    assert sum(p.numel() for x in g for p in x["params"]) == n_train
    g0 = param_groups(m, "retfound_lora_orig", 1e-4)
    assert len(g0) == 1 and g0[0]["lr"] == 1e-4 and sum(p.numel() for p in g0[0]["params"]) == n_train
