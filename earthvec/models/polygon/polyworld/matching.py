"""PolyWorld release graph, with interleaved attention heads and two directed ScoreNets."""

import torch
from torch import nn


def _mlp(*channels, activate_last=False):
    layers = []
    for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
        layers.append(nn.Conv1d(cin, cout, 1))
        if activate_last or i < len(channels) - 2:
            layers.extend([nn.BatchNorm1d(cout), nn.ReLU()])
    return nn.Sequential(*layers)


class _Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        if heads < 1 or dim % heads:
            raise ValueError("embed_dim must be divisible by gnn_heads")
        self.heads = heads
        self.proj = nn.ModuleList(nn.Conv1d(dim, dim, 1) for _ in range(3))
        self.merge = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        # In the released weights, head is the faster moving channel index.
        q, k, v = [proj(x).unflatten(1, (-1, self.heads)) for proj in self.proj]
        scores = torch.einsum("bdhi,bdhj->bhij", q, k) / q.size(1) ** 0.5
        msg = torch.einsum("bhij,bdhj->bdhi", scores.softmax(-1), v)
        return self.merge(msg.flatten(1, 2))


class _Propagation(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = _Attention(dim, heads)
        self.mlp = _mlp(dim * 2, dim * 2, dim)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return x + self.mlp(torch.cat((x, self.attn(x)), 1))


class _GNN(nn.Module):
    def __init__(self, dim, layers, heads):
        super().__init__()
        self.conv_init = _mlp(dim + 2, dim, dim, dim)
        self.layers = nn.Sequential(*[_Propagation(dim, heads) for _ in range(layers)])
        self.conv_desc = _mlp(dim, dim, dim, activate_last=True)
        self.conv_offset = _mlp(dim, dim, dim, 2)
        self.conv_offset.append(nn.Hardtanh())

    def forward(self, features, ij):
        x = self.conv_init(torch.cat((features, ij.transpose(1, 2)), 1))
        x = self.layers(x)
        return self.conv_desc(x), self.conv_offset(x).transpose(1, 2)


class _ScoreNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(2 * dim, 256, 1)
        self.bn1 = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 128, 1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 64, 1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 1, 1)

    def forward(self, descriptors):
        left = descriptors.unsqueeze(-1).expand(-1, -1, -1, descriptors.size(-1))
        pairs = torch.cat((left, left.transpose(2, 3)), 1)
        x = self.bn1(self.conv1(pairs)).relu()
        x = self.bn2(self.conv2(x)).relu()
        x = self.bn3(self.conv3(x)).relu()
        return self.conv4(x).squeeze(1)


class OptimalMatching(nn.Module):
    def __init__(self, dim, layers, heads):
        super().__init__()
        self.gnn = _GNN(dim, layers, heads)
        self.scorenet1 = _ScoreNet(dim)
        self.scorenet2 = _ScoreNet(dim)

    def forward(self, features, coords, valid_mask):
        """Pack valid nodes before BatchNorm, preserving arbitrary padded slot indices."""
        b, n, _ = coords.shape
        h, w = features.shape[-2:]
        scale = coords.new_tensor([w, h])
        scores = features.new_zeros((b, n, n))
        refined = coords.clone()
        for i in range(b):
            idx = torch.arange(n, device=coords.device) if valid_mask is None else valid_mask[i].nonzero().flatten()
            if idx.numel() < 2:
                continue
            xy = coords[i, idx].round().clamp_min(0).minimum(scale - 1)
            col, row = xy.long().unbind(-1)
            selected = features[i, :, row, col].unsqueeze(0)
            ij = (xy * 2 / scale - 1).flip(-1).unsqueeze(0)
            desc, offset = self.gnn(selected, ij)
            affinity = self.scorenet1(desc) + self.scorenet2(desc).transpose(1, 2)
            scores[i, idx[:, None], idx] = affinity[0].to(scores.dtype)
            # Official correction radius is 0.05 in [-1, 1] normalized (row, col).
            corrected = xy + offset[0].flip(-1) * (0.025 * scale)
            if not self.training:
                corrected = corrected.round().clamp_min(0).minimum(scale - 1)
            refined[i, idx] = corrected.to(refined.dtype)
        return refined, scores
