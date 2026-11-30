"""Acquire the official Test100 using the matching Train-only normalization."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mgn_data.prepare_test import prepare
from .ensure import MANIFEST_FILE, download_file, exclusive_lock


def prepare_test(raw: Path, training: Path, destination: Path) -> None:
    with exclusive_lock(raw / ".airfoil-download.lock"):
        for name in ("meta.json", "test.tfrecord"):
            if os.environ.get("AIRFOIL_OFFLINE") == "1" and not (raw / name).is_file():
                raise FileNotFoundError(raw / name)
            download_file(raw, name)
    prepare("airfoil", raw, destination, training / MANIFEST_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("raw", "training", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    prepare_test(args.raw, args.training, args.output)
