"""Optional adapter for any `timm <https://github.com/huggingface/pytorch-image-models>`_ model."""

from __future__ import annotations

from typing import List, Sequence

from torch import Tensor

from earthvec.core.registry import BACKBONES

from .base import Backbone


@BACKBONES.register("timm")
class TimmBackbone(Backbone):
    """Wrap ``timm.create_model(name, features_only=True)``.

    Example: ``build_backbone({"type": "timm", "name": "convnext_tiny"})``.
    """

    def __init__(
        self,
        name: str = "resnet50",
        pretrained: bool = False,
        in_channels: int = 3,
        out_indices: Sequence[int] = (1, 2, 3, 4),
        **kwargs,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as e:  # pragma: no cover
            raise ImportError("The 'timm' backbone requires `pip install timm`.") from e
        self.model = timm.create_model(
            name, pretrained=pretrained, features_only=True, in_chans=in_channels, out_indices=tuple(out_indices), **kwargs
        )
        info = self.model.feature_info
        self.out_channels = list(info.channels())
        self.strides = list(info.reduction())

    def forward(self, x: Tensor) -> List[Tensor]:
        feats = self.model(x)
        # Some transformer models in timm return NHWC features.
        out = []
        for f, c in zip(feats, self.out_channels):
            if f.ndim == 4 and f.shape[1] != c and f.shape[-1] == c:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return out
