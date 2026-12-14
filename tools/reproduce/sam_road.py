"""SAM-Road scene sampling, global point extraction and batched topology queries."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import KDTree


def patch_origins(height, width, size, patches_per_edge, margin):
    """Rounded linspace in the release's x-major order, extended to rectangular scenes."""

    def starts(length):
        if length <= size:
            return [0]
        stop = length - size - margin
        if not 0 <= margin <= stop or patches_per_edge < 2:
            raise ValueError("Invalid SAM-Road sample margin or patch count")
        coords = np.unique(np.rint(np.linspace(margin, stop, patches_per_edge)).astype(int))
        if np.any(np.diff(coords) > size):
            raise ValueError("Increase --patches-per-edge to cover the scene")
        return coords.tolist()

    xs, ys = starts(width), starts(height)
    return [(x, y) for x in xs for y in ys]


def _nms(points, scores, radius):
    """Greedy disk suppression. Keep the release's ordering for tied scores."""
    if not len(points):
        return points
    points = points[np.argsort(scores)[::-1]]
    tree = KDTree(points)
    keep = np.ones(len(points), dtype=bool)
    for i, point in enumerate(points):
        if keep[i]:
            keep[tree.query_ball_point(point, radius)] = False
            keep[i] = True
    return points[keep]


def graph_points(maps, model):
    """Threshold quantized scene probabilities before NMS, in integer pixel xy coordinates."""

    def candidates(probability, threshold, radius):
        mask = (probability * 255).astype(np.uint8)
        y, x = np.nonzero(mask > threshold * 255)
        return _nms(np.column_stack((x, y)), mask[y, x], radius)

    keys = candidates(maps[0], model.node_threshold, model.nms_radius)
    roads = candidates(maps[1], model.road_threshold, model.road_nms_radius)
    priority = np.concatenate((np.ones(len(keys)), np.zeros(len(roads))))
    points = _nms(np.concatenate((keys, roads)), priority, model.road_nms_radius)
    return points.astype(np.float32)


def _queries(points, origins, size, radius, k):
    """Pad patch-local neighbor queries while retaining their global node IDs."""
    groups = []
    for x, y in origins:
        inside = (points >= (x, y)) & (points <= (x + size, y + size))
        groups.append(np.flatnonzero(inside.all(axis=1)))
    shape = (len(groups), max(map(len, groups)))
    local = np.zeros((*shape, 2), np.float32)
    pairs = np.zeros((*shape, k, 2), np.int64)
    valid = np.zeros((*shape, k), bool)
    for b, (ids, origin) in enumerate(zip(groups, origins)):
        n = len(ids)
        if n < 2:
            continue
        xy = local[b, :n]
        np.subtract(points[ids], origin, out=xy)
        # KDTree returns self first and n for missing neighbors.
        dst = KDTree(xy).query(xy, k=k + 1, distance_upper_bound=radius)[1][:, 1:]
        src = np.arange(n)[:, None]
        valid[b, :n] = dst < n
        pairs[b, :n, :, 0] = src
        pairs[b, :n, :, 1] = np.where(dst < n, dst, src)
    return groups, local, pairs, valid


def score_edges(model, points, batches, size, device):
    """Pool both directions and every covering patch before thresholding an undirected edge."""
    edges, scores = [], []
    for origins, features in batches:
        groups, xy, pairs, valid = _queries(points, origins, size, model.neighbor_radius, model.max_neighbors)
        if not valid.any():
            continue
        coords = torch.from_numpy(xy).to(device)
        sampled = model.bilinear_sampler(features.to(device, dtype=torch.float32), coords)
        _, probabilities = model.topo_net(
            coords, sampled, torch.from_numpy(pairs).to(device), torch.from_numpy(valid).to(device)
        )
        for ids, queries, mask in zip(groups, pairs, valid):
            edges.append(ids[queries[mask]])
        scores.append(probabilities[..., 0].float().cpu().numpy()[valid])
    if not scores:
        return np.empty((0, 2), np.int64), np.empty(0, np.float32)
    keys = np.sort(np.concatenate(edges), axis=1)
    unique, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    mean = np.bincount(inverse.ravel(), weights=np.concatenate(scores)) / count
    keep = mean > model.edge_threshold
    return unique[keep], mean[keep]
