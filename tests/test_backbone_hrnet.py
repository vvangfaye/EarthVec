"""Tests for the HRNetV2 backbones."""

from __future__ import annotations

import torch

from earthvec.core.registry import BACKBONES
from earthvec.models.backbones import build_backbone
from earthvec.models.backbones.hrnet import HRNetBackbone, HRNetV2Neck


def test_registered():
    for name in ("hrnet18", "hrnet32", "hrnet48", "hrnet_tiny"):
        assert name in BACKBONES


def test_tiny_forward_backward():
    m = build_backbone("hrnet_tiny")
    x = torch.randn(2, 3, 64, 96, requires_grad=True)
    feats = m(x)
    assert m.strides == [4, 8, 16, 32]
    assert len(feats) == 4
    for f, c, s in zip(feats, m.out_channels, m.strides):
        assert f.shape == (2, c, 64 // s, 96 // s)
    sum(f.mean() for f in feats).backward()
    assert torch.isfinite(x.grad).all()


def test_hrnet18_shapes_and_official_names():
    m = build_backbone("hrnet18").eval()
    assert m.out_channels == [18, 36, 72, 144]
    keys = set(m.state_dict())
    # a few keys of the official HRNetV2 layout (ImageNet / HiSup checkpoints)
    for k in (
        "conv1.weight",
        "bn2.running_var",
        "layer1.0.downsample.0.weight",
        "transition1.1.0.0.weight",
        "stage3.3.fuse_layers.2.0.1.0.weight",
        "stage4.2.fuse_layers.3.0.0.0.weight",
        "stage4.2.branches.3.3.bn2.weight",
    ):
        assert k in keys, k
    with torch.no_grad():
        feats = m(torch.randn(1, 3, 64, 64))
    assert [f.shape[1] for f in feats] == [18, 36, 72, 144]


def test_hrnet48_channels():
    m = build_backbone({"type": "hrnet48"})
    assert m.out_channels == [48, 96, 192, 384]


def test_in_channels_and_weights_path(tmp_path):
    src = build_backbone("hrnet_tiny")
    path = tmp_path / "w.pth"
    torch.save({"state_dict": {"module." + k: v for k, v in src.state_dict().items()}}, path)
    dst = build_backbone("hrnet_tiny", in_channels=4, weights_path=str(path))
    assert isinstance(dst, HRNetBackbone)
    assert dst.conv1.weight.shape[1] == 4
    torch.testing.assert_close(dst.stage4[0].branches[0][0].conv1.weight, src.stage4[0].branches[0][0].conv1.weight)
    # cyclic channel copy, rescaled by 3/4
    torch.testing.assert_close(dst.conv1.weight[:, 3], src.conv1.weight[:, 0] * 3 / 4)
    out = dst(torch.randn(1, 4, 64, 64))
    assert out[0].shape[1] == dst.out_channels[0]


def test_v2_neck():
    m = build_backbone("hrnet_tiny")
    neck = HRNetV2Neck(m.out_channels, 32)
    y = neck(m(torch.randn(1, 3, 64, 64)))
    assert y.shape == (1, 32, 16, 16)
