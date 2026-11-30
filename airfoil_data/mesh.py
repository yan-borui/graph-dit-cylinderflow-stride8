"""Paired Airfoil meshes and piecewise-linear transfers on the fluid triangles."""

from __future__ import annotations

import os

import h5py

import numpy as np

VARIANT = os.environ.get("AIRFOIL_MESH", "fixed")
if VARIANT not in ("fixed", "remesh"):
    raise ValueError("AIRFOIL_MESH must be fixed or remesh")

REVISION = f"airfoil.uvp.stride8.65.{VARIANT}.v1"
SPLIT_CODE = {"train": 0, "validation": 1, "test": 2}


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def signed_area2(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[..., i]] for i in range(3))
    return cross(b - a, c - a)


def orient(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    cells = cells.copy()
    area = signed_area2(points, cells)
    if not np.isfinite(area).all() or np.any(area == 0):
        raise ValueError("nonfinite or degenerate Airfoil triangle")
    cells[area < 0] = cells[area < 0][:, [0, 2, 1]]
    return cells


def remesh(
    points: np.ndarray, cells: np.ndarray, labels: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Move only interior vertices, then replace diagonals of convex fluid quads."""
    faces = orient(points, cells)
    edge_faces = {}
    for face_index, (a, b, c) in enumerate(faces.tolist()):
        for i, j, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            edge_faces.setdefault((min(i, j), max(i, j)), []).append(
                (face_index, opposite)
            )
    locked = labels.reshape(-1) != 0
    for edge, adjacent in edge_faces.items():
        if len(adjacent) == 1:
            locked[list(edge)] = True
        elif len(adjacent) != 2:
            raise ValueError("non-manifold source edge")
    area = signed_area2(points, faces)
    height = np.full(len(points), np.inf)
    for k in range(3):
        edge = points[faces[:, (k + 1) % 3]] - points[faces[:, (k + 2) % 3]]
        np.minimum.at(height, faces[:, k], area / np.linalg.norm(edge, axis=1))
    if not np.isfinite(height).all():
        raise ValueError("source contains an isolated vertex")
    theta = rng.uniform(0, 2 * np.pi, len(points))
    length = 0.22 * height * np.sqrt(rng.random(len(points)))
    offset = length[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    offset[locked] = 0
    # Quantize before checking orientations and computing transfers, as stored in HDF5.
    for _ in range(16):
        moved = (points + offset).astype("float32").astype("float64")
        if np.all(signed_area2(moved, faces) > 0.45 * area):
            break
        offset *= 0.5
    else:
        raise ValueError(
            "unable to preserve cell orientation after moving interior points"
        )

    def quality(pair):
        verts = moved[pair]
        lengths2 = np.sum((verts - np.roll(verts, 1, axis=1)) ** 2, axis=(1, 2))
        return np.min(np.abs(signed_area2(moved, pair)) / lengths2)

    candidates = [edge for edge, adjacent in edge_faces.items() if len(adjacent) == 2]
    used_faces = set()
    new_edges = set()
    for k in rng.permutation(len(candidates)):
        u, v = candidates[k]
        (f, a), (g, b) = edge_faces[(u, v)]
        diagonal = (min(a, b), max(a, b))
        if (
            f in used_faces
            or g in used_faces
            or diagonal in edge_faces
            or diagonal in new_edges
        ):
            continue
        side_u = cross(moved[b] - moved[a], moved[u] - moved[a])
        side_v = cross(moved[b] - moved[a], moved[v] - moved[a])
        if side_u * side_v >= 0:
            continue
        old = faces[[f, g]]
        proposed = np.array([[a, b, u], [b, a, v]])
        if quality(proposed) < 0.9 * quality(old):
            continue
        faces[[f, g]] = orient(moved, proposed)
        used_faces.update((f, g))
        new_edges.add(diagonal)
        if len(new_edges) >= max(1, len(faces) // 12):
            break
    if not new_edges or not np.any(moved != points):
        raise ValueError(
            "remesh requires both new interior locations and a changed triangulation"
        )
    return moved.astype("float32"), faces


def barycentric(
    points: np.ndarray, triangles: np.ndarray, queries: np.ndarray
) -> np.ndarray:
    a, b, c = (points[triangles[:, i]] for i in range(3))
    offset = queries - a
    det = cross(b - a, c - a)
    wb, wc = cross(offset, c - a) / det, cross(b - a, offset) / det
    return np.stack((1 - wb - wc, wb, wc), axis=1)


def vertex_map(
    source: np.ndarray, faces: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Locate each query in existing fluid cells, with a bounding-box fallback after flips."""
    source = source.astype("float64")
    query = query.astype("float64")
    moving = np.flatnonzero(np.any(source != query, axis=1))
    vertices = np.repeat(np.arange(len(query), dtype=np.int32)[:, None], 3, axis=1)
    weights = np.zeros((len(query), 3), dtype=np.float64)
    weights[:, 0] = 1
    if not len(moving):
        return vertices, weights
    faces = orient(source, faces)
    ids = np.full(len(query), len(faces), dtype=np.int64)
    # The displacement is bounded by the local altitude. Most inverse queries
    # after a flip also lie in the one-ring of their corresponding vertex.
    for corner in range(3):
        nodes = faces[:, corner]
        inside = (barycentric(source, faces, query[nodes]) >= -1e-9).all(axis=1)
        np.minimum.at(ids, nodes[inside], np.flatnonzero(inside))
    missing = moving[ids[moving] == len(faces)]
    if len(missing):
        triangles = source[faces]
        lower, upper = triangles.min(axis=1), triangles.max(axis=1)
        for node in missing:
            candidates = np.flatnonzero(
                ((query[node] >= lower) & (query[node] <= upper)).all(axis=1)
            )
            inside = (barycentric(source, faces[candidates], query[node]) >= -1e-9).all(
                axis=1
            )
            if not inside.any():
                raise ValueError(
                    f"Query vertex {node} lies outside the fluid triangulation"
                )
            ids[node] = candidates[inside][0]
    vertices[moving] = faces[ids[moving]]
    weights[moving] = barycentric(source, vertices[moving], query[moving])
    if not np.isfinite(weights).all() or weights.min() < -1e-7:
        raise ValueError("Invalid barycentric weights")
    return vertices, weights


def transfer(
    fields: np.ndarray, indices: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Transfer [T,N,C] physical values without creating a [T,N,3,C] array."""
    result = np.zeros((len(fields), len(indices), fields.shape[-1]), dtype=np.float64)
    for corner in range(3):
        result += fields[:, indices[:, corner], :] * weights[None, :, corner, None]
    return result.astype(fields.dtype, copy=False)


def prepare_case(
    group: h5py.Group,
    points: np.ndarray,
    cells: np.ndarray,
    labels: np.ndarray,
    uvp: np.ndarray,
    split: str,
    ordinal: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Store both maps and exact evaluation truth, returning the model's mesh and UVP."""
    reference = group.create_group("reference")
    seed = [0, SPLIT_CODE[split], int(ordinal)]
    reference.attrs.update(
        variant=VARIANT, seed=seed, source_split=split, source_index=ordinal
    )
    if VARIANT == "remesh":
        moved, new_cells = remesh(
            points.astype("float64"), cells, labels, np.random.default_rng(seed)
        )
    else:
        moved, new_cells = points, cells
    forward = vertex_map(points, cells, moved)
    inverse = vertex_map(moved, new_cells, points)
    for name, (indices, weights) in (("forward", forward), ("inverse", inverse)):
        reference.create_dataset(name + "_vertices", data=indices, compression="lzf")
        reference.create_dataset(name + "_weights", data=weights, compression="lzf")
    if VARIANT == "remesh" and split != "train":
        reference.create_dataset("mesh_pos", data=points)
        reference.create_dataset("cells", data=cells)
        reference.create_dataset(
            "uvp", data=uvp, chunks=(1, len(points), 3), compression="lzf"
        )
    model_field = transfer(uvp, *forward) if VARIANT == "remesh" else uvp
    return moved, new_cells, model_field
