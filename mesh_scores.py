"""Store paired physical-space measurements with an immutable evaluation identity."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def publish(file: Path, value: dict) -> None:
    """Publish once, or verify an identical record from a resumed evaluation."""
    file.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=file.parent, delete=False
    ) as out:
        temporary = Path(out.name)
        out.write(encoded + "\n")
    try:
        try:
            os.link(temporary, file)
        except FileExistsError:
            if json.loads(file.read_text(encoding="utf-8")) != json.loads(encoded):
                raise ValueError(f"Different result already exists in {file}")
    finally:
        temporary.unlink()


def write_case(directory: Path, label: int, row: dict) -> None:
    publish(
        directory / "cases" / f"{row['source_index']:04d}-{label}.json",
        dict(row, sampling_label=label),
    )


def write_identity(
    directory: Path,
    *,
    dataset: str,
    mesh: str,
    method: str,
    split: str,
    sampling: str,
    labels: list[int],
    checkpoint: str,
    **details,
) -> None:
    publish(
        directory / "identity.json",
        {
            "dataset": dataset,
            "mesh": mesh,
            "method": method,
            "split": split,
            "sampling": sampling,
            "labels": labels,
            "checkpoint": checkpoint,
            "raw_trajectory_count": 100,
            "forecast_frames": [1, 64],
            **details,
        },
    )
