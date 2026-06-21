#!/usr/bin/env python3
"""Minimal road graph extraction from SAM-Road masks. No C-library dependencies."""

import numpy as np
import scipy.ndimage
import scipy.spatial
from collections import defaultdict


def get_points_from_mask(mask, threshold, nms_radius):
    """Extract keypoints from a mask using threshold + NMS."""
    # Find local maxima above threshold
    data_max = scipy.ndimage.maximum_filter(mask, size=nms_radius*2+1)
    maxima = (mask == data_max) & (mask > threshold)
    yx = np.argwhere(maxima)  # (y, x) pairs
    scores = mask[maxima]
    # Sort by score descending
    order = np.argsort(scores)[::-1]
    return yx[order], scores[order]


def extract_graph(mask_road, mask_kp, road_thresh=0.05, kp_thresh=0.05,
                  nms_radius=8, connect_radius=30):
    """
    Extract road graph from SAM-Road output masks.

    Args:
        mask_road: Road probability mask [H,W] in [0,1]
        mask_kp: Keypoint/intersection mask [H,W] in [0,1]
        road_thresh: Road pixel threshold
        kp_thresh: Keypoint threshold
        nms_radius: NMS radius in pixels
        connect_radius: Max distance to connect points into edges

    Returns:
        nodes: (N,2) array of (y,x) coordinates
        edges: list of (node_i, node_j) index pairs
    """
    # Get keypoints and road points
    kp, kp_scores = get_points_from_mask(mask_kp, kp_thresh, nms_radius)
    rp, rp_scores = get_points_from_mask(mask_road, road_thresh, nms_radius)

    # Combine: keypoints get priority (score=1), road points get score=0
    if len(kp) == 0 and len(rp) == 0:
        return np.zeros((0, 2)), []

    all_pts = []
    all_scores = []
    if len(kp) > 0:
        all_pts.append(kp)
        all_scores.append(np.ones(len(kp)))  # priority
    if len(rp) > 0:
        all_pts.append(rp)
        all_scores.append(np.zeros(len(rp)))

    points = np.vstack(all_pts)
    scores = np.concatenate(all_scores)

    # NMS across combined points
    tree = scipy.spatial.KDTree(points)
    kept = np.ones(len(points), dtype=bool)
    order = np.argsort(scores)[::-1]
    for idx in order:
        if not kept[idx]:
            continue
        neighbors = tree.query_ball_point(points[idx], r=nms_radius)
        for n in neighbors:
            if scores[n] < scores[idx] or (scores[n] == scores[idx] and n != idx):
                kept[n] = False

    nodes = points[kept]
    print(f"  {len(nodes)} nodes after NMS (from {len(points)} candidates)")

    if len(nodes) < 2:
        # Single node — no edges
        edges_list = []
        return nodes, edges_list

    # Connect nearby nodes with edges
    tree2 = scipy.spatial.KDTree(nodes)
    edges_set = set()

    for i, pt in enumerate(nodes):
        neighbors = tree2.query_ball_point(pt, r=connect_radius)
        for j in neighbors:
            if j <= i:
                continue
            # Check if there's road mask evidence along the connection
            # Simple check: midpoint should have road probability
            mid = ((nodes[i] + nodes[j]) / 2).astype(int)
            mid_y, mid_x = mid[0], mid[1]
            if 0 <= mid_y < mask_road.shape[0] and 0 <= mid_x < mask_road.shape[1]:
                if mask_road[mid_y, mid_x] > road_thresh * 0.5:
                    edges_set.add((i, j))

    edges_list = list(edges_set)
    print(f"  {len(edges_list)} edges connecting nodes")

    return nodes, edges_list
