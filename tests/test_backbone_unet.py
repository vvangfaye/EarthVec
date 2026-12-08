"""Tests for the plain U-Net encoder backbones (``unet`` and ``unet_small``)."""

from __future__ import annotations

import pytest
import torch

from earthvec.core.registry import BACKBONES
from earthvec.models.backbones import build_backbone
from earthvec.models.backbones.unet import UNetEncoder
from earthvec.models.necks import UNetDecoder


def test_unet_registered():
    assert "unet" in BACKBONES
    assert "unet_small" in BACKBONES


@pytest.mark.parametrize(
    "name,expected_channels",
    [
        ("unet", [32, 64, 128, 256, 512]),
        ("unet_small", [8, 16, 32, 64, 128]),
    ],
)
def test_unet_shapes_channels_strides(name, expected_channels):
    m = build_backbone(name).eval()
    assert isinstance(m, UNetEncoder)
    assert m.out_channels == expected_channels
    assert m.strides == [1, 2, 4, 8, 16]

    x = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        feats = m(x)
    assert len(feats) == 5
    for f, c, s in zip(feats, m.out_channels, m.strides):
        assert f.shape == (2, c, 64 // s, 96 // s)
        assert torch.isfinite(f).all()


@pytest.mark.parametrize("name", ["unet", "unet_small"])
def test_unet_in_channels_4(name):
    m = build_backbone({"type": name, "in_channels": 4})
    x = torch.randn(1, 4, 64, 64, requires_grad=True)
    feats = m(x)
    assert len(feats) == len(m.out_channels) == len(m.strides)
    for f, c, s in zip(feats, m.out_channels, m.strides):
        assert f.shape == (1, c, 64 // s, 64 // s)
    sum(f.mean() for f in feats).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_unet_custom_depth_and_decoder():
    m = build_backbone("unet_small", in_channels=4, base_channels=6, depth=3)
    assert m.out_channels == [6, 12, 24, 48]
    assert m.strides == [1, 2, 4, 8]
    dec = UNetDecoder(m.out_channels, m.strides, list(reversed(m.out_channels[:-1])), out_channels=12)
    x = torch.randn(1, 4, 48, 64)
    y = dec(m(x))
    assert y.shape == (1, 12, 48, 64)
