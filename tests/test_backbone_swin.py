"""Tests for the Swin Transformer backbones."""

from __future__ import annotations

import pytest
import torch

from earthvec.core.registry import BACKBONES
from earthvec.models.backbones import build_backbone
from earthvec.models.backbones.swin import SwinTransformer, load_swin_pretrained


def test_swin_registered():
    for name in ("swin_t", "swin_s", "swin_b", "swin_b_224", "swin_l"):
        assert name in BACKBONES


@pytest.mark.parametrize(
    "name,expected_channels,size",
    [
        ("swin_t", [96, 192, 384, 768], 64),
        ("swin_t", [96, 192, 384, 768], 128),
        ("swin_b", [128, 256, 512, 1024], 64),
    ],
)
def test_swin_shapes_and_strides(name, expected_channels, size):
    model = build_backbone(name, pretrained=False).eval()
    assert isinstance(model, SwinTransformer)
    assert model.out_channels == expected_channels
    assert model.strides == [4, 8, 16, 32]
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        feats = model(x)
    assert isinstance(feats, list) and len(feats) == 4
    for feat, ch, stride in zip(feats, model.out_channels, model.strides):
        assert feat.shape == (1, ch, size // stride, size // stride)
        assert torch.isfinite(feat).all()


def test_swin_t_backward_and_forward_stage():
    model = build_backbone("swin_t", pretrained=False, depths=(1, 1, 2, 1))
    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    feats = model(x)
    assert len(feats) == 4
    sum(f.mean() for f in feats).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    model.eval()
    with torch.no_grad():
        x_eval = torch.randn(1, 3, 64, 64)
        all_feats = model(x_eval)
        stage0 = model.forward_stage(x_eval, 0)
    torch.testing.assert_close(stage0, all_feats[0])


def test_swin_custom_in_channels_and_pretrained_loading(tmp_path):
    src = build_backbone("swin_t", pretrained=False, depths=(1, 1, 1, 1), window_size=7)
    ckpt_path = tmp_path / "swin_legacy.pth"
    wrapped = {"state_dict": {"module.backbone." + k: v for k, v in src.state_dict().items()}}
    torch.save(wrapped, ckpt_path)

    # Custom 4-channel input + different window size (tests cyclic conv copy + rel-pos bias resize)
    dst = build_backbone(
        "swin_t",
        pretrained=str(ckpt_path),
        in_channels=4,
        depths=(1, 1, 1, 1),
        window_size=4,
    ).eval()
    assert dst.patch_embed.proj.weight.shape[1] == 4
    torch.testing.assert_close(
        dst.patch_embed.proj.weight[:, 3],
        src.patch_embed.proj.weight[:, 0] * (3.0 / 4.0),
    )
    torch.testing.assert_close(dst.norm3.weight, src.norm3.weight)

    with torch.no_grad():
        feats = dst(torch.randn(1, 4, 64, 64))
    assert len(feats) == 4
    assert [f.shape for f in feats] == [
        (1, 96, 16, 16),
        (1, 192, 8, 8),
        (1, 384, 4, 4),
        (1, 768, 2, 2),
    ]

    # Direct load_swin_pretrained with Path object
    dst2 = build_backbone("swin_t", pretrained=False, in_channels=3, depths=(1, 1, 1, 1), window_size=7)
    res = load_swin_pretrained(dst2, ckpt_path, strict=True)
    assert not res.missing_keys and not res.unexpected_keys


def test_swin_legacy_key_names():
    model = build_backbone("swin_t", pretrained=False, depths=(1, 1, 1, 1))
    keys = set(model.state_dict().keys())
    for expected in (
        "patch_embed.proj.weight",
        "patch_embed.norm.weight",
        "layers.0.blocks.0.norm1.weight",
        "layers.0.blocks.0.attn.relative_position_bias_table",
        "layers.0.blocks.0.attn.relative_position_index",
        "layers.0.blocks.0.attn.qkv.weight",
        "layers.0.blocks.0.mlp.fc1.weight",
        "layers.0.downsample.reduction.weight",
        "norm0.weight",
        "norm3.weight",
    ):
        assert expected in keys, expected
