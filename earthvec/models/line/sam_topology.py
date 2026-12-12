"""Components and strict weight import for the ViT-B SAM-Road release."""

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from earthvec.models.backbones.sam_vit import LayerNorm2d


def map_decoder(channels):
    return nn.Sequential(
        nn.ConvTranspose2d(channels, 128, 2, stride=2),
        LayerNorm2d(128),
        nn.GELU(),
        nn.ConvTranspose2d(128, 64, 2, stride=2),
        nn.GELU(),
        nn.ConvTranspose2d(64, 32, 2, stride=2),
        nn.GELU(),
        nn.ConvTranspose2d(32, 2, 2, stride=2),
    )


class BilinearSampler(nn.Module):
    def forward(self, features, points):
        # The last patch may include right/bottom padding. Coordinates are
        # measured on that padded grid, then the pixel decoder crops the masks.
        h, w = features.shape[-2:]
        grid = torch.stack((points[..., 0] / (16 * w), points[..., 1] / (16 * h)), -1)
        sampled = F.grid_sample(features, (2 * grid - 1).unsqueeze(2), align_corners=False)
        return sampled.squeeze(-1).transpose(1, 2)


class TopoNet(nn.Module):
    """Attend over neighbors using source and destination features and raw xy displacements."""

    def __init__(self, feature_dim=256):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, 128)
        self.pair_proj = nn.Linear(258, 128)
        layer = nn.TransformerEncoderLayer(128, 4, 128, dropout=0.1, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(layer, 3)
        self.output_proj = nn.Linear(128, 1)

    def zero_loss(self, features):
        return features.sum() * 0 + sum(p.sum() * 0 for p in self.parameters())

    def forward(self, points, point_features, pairs, pairs_valid):
        b, n, k, _ = pairs.shape
        if not (b and n and k):
            logits = point_features.new_zeros((b, n, k, 1)) + self.zero_loss(point_features)
            return logits, logits.sigmoid()
        features = F.relu(self.feature_proj(point_features))
        batch = torch.arange(b, device=pairs.device)[:, None, None]
        src, dst = pairs.unbind(-1)
        delta = points[batch, dst] - points[batch, src]
        tokens = torch.cat((features[batch, src], features[batch, dst], delta), -1)
        tokens = F.relu(self.pair_proj(tokens)).reshape(b * n, k, 128)
        valid = pairs_valid.bool().reshape(b * n, k)
        # Completely masked attention rows would give undefined softmax values.
        padding = ~valid & valid.any(-1, keepdim=True)
        encoded = self.transformer_encoder(tokens, src_key_padding_mask=padding)
        logits = self.output_proj(encoded.reshape(b, n, k, 128))
        return logits, logits.sigmoid()


def read_weights(checkpoint):
    """Read a raw PyTorch or Lightning state dict without executing pickle payloads."""
    if not isinstance(checkpoint, Mapping):
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model"):
        if isinstance(checkpoint.get(key), Mapping):
            checkpoint = checkpoint[key]
    weights = {}
    for name, value in checkpoint.items():
        while name.startswith(("model.", "module.", "sam_road.", "sam.")):
            name = name.split(".", 1)[1]
        if name in weights or not isinstance(value, torch.Tensor):
            raise ValueError(f"Invalid or duplicate checkpoint entry {name}")
        weights[name] = value
    return weights


def load_encoder_weights(encoder, checkpoint, interpolation):
    if interpolation not in ("bicubic", "bilinear"):
        raise ValueError("interpolation must be bicubic or bilinear")
    weights = read_weights(checkpoint)
    prefix = "image_encoder."
    if any(k.startswith(prefix) for k in weights):
        weights = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    expected = encoder.state_dict()
    if weights.keys() != expected.keys():
        raise RuntimeError(f"Invalid SAM image_encoder keys: {sorted(weights.keys() ^ expected.keys())}")
    pos = weights["pos_embed"]
    if pos.ndim != 4 or pos.shape[1] < 1:
        raise RuntimeError("Invalid SAM pos_embed shape")
    src, dst = pos.shape[1], encoder.pos_embed.shape[1]
    # Validate the entire source grid before resizing. Never interpolate a
    # malformed head dimension, a local window, or an unrelated tensor.
    shapes = {k: v.shape for k, v in expected.items()}
    shapes["pos_embed"] = (1, src, src, encoder.pos_embed.shape[-1])
    relative = []
    for i, block in enumerate(encoder.blocks):
        if not block.window_size and block.attn.use_rel_pos:
            for axis in ("h", "w"):
                key = f"blocks.{i}.attn.rel_pos_{axis}"
                shapes[key] = (2 * src - 1, shapes[key][1])
                relative.append(key)
    for key, shape in shapes.items():
        if weights[key].shape != shape:
            raise RuntimeError(f"size mismatch for {key}: expected {shape}, got {weights[key].shape}")
    if src != dst:
        pos = F.interpolate(pos.permute(0, 3, 1, 2), size=(dst, dst), mode=interpolation, align_corners=False)
        weights["pos_embed"] = pos.permute(0, 2, 3, 1)
        for key in relative:
            weights[key] = F.interpolate(
                weights[key][None, None], size=expected[key].shape, mode=interpolation, align_corners=False
            )[0, 0]
    return encoder.load_state_dict(weights, strict=True)
