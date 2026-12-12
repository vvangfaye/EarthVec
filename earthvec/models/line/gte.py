"""Full-resolution Sat2Graph targets and reciprocal direction matching."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from earthvec.core.structures import GraphFeature
from earthvec.postprocess.line_extract import _node_endpoints, compact_graph, vectors_to_lines


def road_graph(vectors, snap_tol, endpoint_tol):
    """Respect explicit graph IDs, including coincident nodes on different decks.

    For polylines, join shared endpoints and T junctions, but never infer a
    junction just because two interiors pass through the same coordinate.
    """
    nodes, edges, lines = [], [], []
    for item in vectors:
        if isinstance(item, GraphFeature):
            edges.extend(item.edges + len(nodes))
            nodes.extend(item.nodes)
        else:
            lines.extend(vectors_to_lines(item))

    def key(point):
        return tuple(np.rint(point / max(snap_tol, 1e-12)).astype(np.int64))

    if endpoint_tol > 0 and len(lines) > 1:
        lines = _node_endpoints(lines, endpoint_tol)
    endpoints = {key(x) for line in lines for x in (line[0], line[-1])}
    lookup = {}
    for line in lines:
        path = []
        for point in line:
            k = key(point)
            idx = lookup.get(k)
            if idx is None:
                idx = len(nodes)
                nodes.append(point)
                if k in endpoints:
                    lookup[k] = idx
            path.append(idx)
        edges.extend(zip(path, path[1:]))
    return compact_graph(np.asarray(nodes).reshape(-1, 2), np.asarray(edges, dtype=np.int64).reshape(-1, 2))


@lru_cache(maxsize=16)
def _disk(radius):
    return tuple(
        (dx, dy)
        for dx in range(-radius, radius + 1)
        for dy in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    )


def _separate(nodes, neighbors, height, width, radius):
    """Place junctions first. Prefer small shifts along the original road."""
    original = np.clip(np.floor(nodes), 0, [width - 1, height - 1]).astype(np.int64)
    placed = original.copy()
    occupied = {}
    disk = _disk(radius)
    order = sorted(range(len(nodes)), key=lambda i: (len(neighbors[i]) == 2, -len(neighbors[i]), i))

    for i in order:
        x, y = map(int, original[i])

        def admissible(a, b):
            if not (0 <= a < width and 0 <= b < height) or (a, b) in occupied:
                return False
            for dx, dy in disk:
                other = occupied.get((a + dx, b + dy))
                if other is not None and other not in neighbors[i]:
                    return False
            return True

        if not admissible(x, y):
            # A bounded local search prevents deformations far outside the crossing.
            # In crowded tiles relax separation before sacrificing a node's identity.
            direction = nodes[neighbors[i][0]] - nodes[i] if neighbors[i] else np.zeros(2)
            direction = direction / max(float(np.linalg.norm(direction)), 1e-9)

            def cost(delta):
                dx, dy = delta
                return dx * dx + dy * dy + 2 * (dx * direction[1] - dy * direction[0]) ** 2

            free = [
                (x + dx, y + dy)
                for dx, dy in sorted(_disk(max(2, 2 * radius + 1)), key=cost)
                if 0 <= x + dx < width and 0 <= y + dy < height and (x + dx, y + dy) not in occupied
            ]
            if not free:
                raise ValueError("GTE has no free local cell for a distinct road vertex")
            x, y = next((cell for cell in free if admissible(*cell)), free[0])
        occupied[x, y] = i
        placed[i] = x, y
    return placed


def encode_official(nodes, edges, height, width, scale, conflict_radius):
    """One vertex probability followed by six interleaved (p, dx, dy) slots."""
    if conflict_radius < 0:
        raise ValueError("conflict_radius must be nonnegative")
    result = np.zeros((19, height, width), dtype=np.float32)
    neighbors = [[] for _ in nodes]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    xy = _separate(nodes, neighbors, height, width, int(conflict_radius))
    for i, (x, y) in enumerate(xy):
        result[0, y, x] = 1
        available = set(range(6))
        for j in sorted(neighbors[i], key=lambda j: np.linalg.norm(xy[j] - xy[i])):
            if not available:
                break
            dx, dy = xy[j] - xy[i]
            # The upstream data loader indexes coordinates by row then column.
            sector = int((math.atan2(dx, dy) + math.pi) / (math.pi / 3)) % 6
            slot = min(available, key=lambda k: (min((k - sector) % 6, (sector - k) % 6), k))
            available.remove(slot)
            start = 1 + 3 * slot
            result[start : start + 3, y, x] = 1, dx / scale, dy / scale
    return torch.from_numpy(result)


def split_gte(gte):
    """Split [...,19,H,W] into vertex, edge and [...,6,2,H,W] vector planes."""
    if gte.shape[-3] != 19:
        raise ValueError("official_19ch requires exactly 19 channels")
    slots = gte[..., 1:, :, :].reshape(*gte.shape[:-3], 6, 3, *gte.shape[-2:])
    return gte[..., :1, :, :], slots[..., 0, :, :], slots[..., 1:, :, :]


def _cosine_distance(a, b):
    denominator = math.hypot(*a) * math.hypot(*b)
    if denominator == 0:
        return 1.0
    return max(0.0, 1.0 - float(a @ b) / denominator)


def match_direction(source, tip, candidates, nodes, active_tips, radius, weight):
    """Rank by tip distance plus forward and reciprocal angular penalties.

    Fall back to the release's tighter, one-sided search for missing reverse edges.
    """
    vector = tip - source
    length = math.hypot(*vector)
    best = (radius, -1)
    relaxed = (radius, -1)
    for v in candidates:
        error = math.hypot(*(nodes[v] - tip))
        if error > length or length == 0:
            continue
        actual = nodes[v] - source
        forward = weight * _cosine_distance(vector, actual)
        reverse = min((_cosine_distance(-actual, other - nodes[v]) for other, _ in active_tips[v]), default=1.0)
        best = min(best, (error + forward + weight * reverse, v))
        if error <= length * 0.5:
            relaxed = min(relaxed, (error + 2 * forward, v))
    return best[1] if best[1] >= 0 else relaxed[1]
