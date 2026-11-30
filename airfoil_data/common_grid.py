"""Evaluate decoded physical fields on the original Airfoil mesh."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .mesh import REVISION, VARIANT, signed_area2, transfer


def velocity_error(prediction: np.ndarray, truth: np.ndarray, area: np.ndarray) -> dict:
    """Relative velocity RMSE over future frames and separately for each frame."""
    uv = truth[1:, :, :2].astype(np.float64)
    diff = prediction[1:, :, :2].astype(np.float64) - uv
    denominator = np.einsum("tnc,n,tnc->t", uv, area, uv)
    numerator = np.einsum("tnc,n,tnc->t", diff, area, diff)
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ValueError("original-mesh reference has invalid velocity energy")
    return {
        "uv_relative_rmse": float(np.sqrt(numerator.sum() / denominator.sum())),
        "frame_uv": np.sqrt(numerator / denominator).tolist(),
    }


def score(dataset: Path, index: int, prediction: np.ndarray) -> dict:
    """Read reference fields after inference; use exactly the same original query nodes."""
    with h5py.File(dataset, "r") as handle:
        if handle.attrs["dataset_revision"] != REVISION:
            raise ValueError("forecast and reference mesh variants disagree")
        group = handle[f"trajectory_{index:04d}"]
        reference = group["reference"]
        if reference.attrs["variant"] != VARIANT:
            raise ValueError("trajectory mesh variant differs from the dataset")
        source = reference if VARIANT == "remesh" else group
        points, triangles, truth = (
            source[name][:] for name in ("mesh_pos", "cells", "uvp")
        )
        if prediction.shape != truth.shape or len(truth) != 65:
            raise ValueError(
                "forecast and reference must cover the same 65 frames and vertices"
            )
        restored = truth
        if VARIANT == "remesh":
            inverse = reference["inverse_vertices"][:], reference["inverse_weights"][:]
            prediction = transfer(prediction, *inverse)
            restored = transfer(group["uvp"][:], *inverse)
        source_index = int(reference.attrs["source_index"])
        split = str(reference.attrs["source_split"])
    triangles = triangles.astype(np.int64)
    triangle_area = np.abs(signed_area2(points.astype(np.float64), triangles)) / 2
    area = np.bincount(
        triangles.ravel(),
        weights=np.repeat(triangle_area / 3, 3),
        minlength=len(points),
    )
    if np.any(area <= 0) or not np.isfinite(truth).all():
        raise ValueError("invalid original mesh or reference field")
    result = {
        "source_index": source_index,
        "split": split,
        "mesh": VARIANT,
        "roundtrip_uv_relative_rmse": velocity_error(restored, truth, area)[
            "uv_relative_rmse"
        ],
        "finite": bool(np.isfinite(prediction).all()),
    }
    if result["finite"]:
        result.update(velocity_error(prediction, truth, area))
        pressure = prediction[1:, :, 2].astype(np.float64) - truth[1:, :, 2]
        pressure -= (pressure @ area / area.sum())[:, None]
        result["pressure_gauge_free_rmse"] = float(
            np.sqrt(np.sum(pressure**2 * area) / (64 * area.sum()))
        )
    return result
