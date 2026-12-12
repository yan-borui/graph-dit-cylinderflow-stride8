"""Prepare and launch the matched 1+64 experiment on a shared filesystem."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import torch

from mesh_scores import publish
from .config import load_config
from .data import DATA_REVISION, Dataset
from .representation import PERSONAL_AE_FORMAT
from .portable_lock import DirectoryLock
from .representation import load_artifacts, paths, prepare

DATASET = "cylinderflow"
ROOT = Path(__file__).resolve().parents[1]


def module(name: str, *args: object) -> None:
    subprocess.run([sys.executable, "-m", name, *map(str, args)], cwd=ROOT, check=True)


def calibration(artifacts: Path, identity: dict, head_width: int) -> list[float]:
    """Fit per-axis wavelengths in physical coordinate units on Train coarse meshes."""
    file = artifacts / "spatial_wavelengths.json"
    with DirectoryLock(str(file) + ".lock", wait=True):
        if not file.exists():
            spacing, spans = [], []
            with h5py.File(artifacts / "train_latents.h5", "r") as cache:
                for index in cache["sim_indices"][:]:
                    group = cache[f"sim_{index:05d}"]
                    points = group["positions"][:].astype(np.float64)
                    left, right = np.where(np.triu(group["graph_hops"][:] == 1, k=1))
                    lengths = np.linalg.norm(points[left] - points[right], axis=1)
                    if not len(lengths) or np.any(lengths <= 0):
                        raise ValueError(
                            f"Invalid coarse edges at Train trajectory {index}"
                        )
                    spacing.append(float(np.median(lengths)))
                    spans.append(float(np.max(np.ptp(points, axis=0))))
            lower, upper = 4 * np.median(spacing), np.median(spans)
            if not 0 < lower < upper:
                raise ValueError(f"Invalid Train wavelength interval {lower}, {upper}")
            publish(
                file,
                {
                    "representation_id": identity["representation_id"],
                    "artifact_id": identity["artifact_id"],
                    "train_count": len(spacing),
                    "units": "physical mesh coordinates",
                    "rule": "4 x median trajectory median edge to median maximum axis span",
                    "wavelengths": np.geomspace(lower, upper, head_width // 4).tolist(),
                },
            )
        record = json.loads(file.read_text())
    if (record["artifact_id"], record["representation_id"]) != (
        identity["artifact_id"],
        identity["representation_id"],
    ):
        raise ValueError("Wavelengths belong to a different representation")
    return record["wavelengths"]


def prepare_data(dataset_root: Path, role_root: Path, raw: Path, export: dict) -> Path:
    data = dataset_root / "data"
    from .fetch import fetch_data

    with DirectoryLock(str(data) + ".fetch", wait=True):
        fetch_data(data)
    physical, manifest = paths(data)
    view = role_root / "input"
    view.mkdir(parents=True, exist_ok=True)
    linked, frozen_manifest = paths(view)
    with DirectoryLock(str(view) + ".lock", wait=True):
        if not linked.exists():
            linked.symlink_to(physical.resolve())
        if not linked.samefile(physical):
            raise ValueError("Frozen physical input view points to different data")
        values = json.loads(manifest.read_text())
        values["train_only_normalization"] = export["normalization"]
        publish(frozen_manifest, values)
    data = view
    return data


def validate_export(export: dict, role: str) -> None:
    if not export.get("representation_id"):
        raise ValueError(
            "A VGAE dit_autoencoder.pt with a representation ID is required"
        )
    if role in ("plain", "original"):
        metadata = export.get("metadata", {})
        selection = export.get(
            "checkpoint_selection", metadata.get("checkpoint_selection", {})
        )
        epoch = selection.get("best_epoch", selection.get("epoch"))
        expected = {"plain": (1740, "plain"), "original": (1180, None)}[role]
        attention = export["arch"].get("coarse_attention") or {}
        if (epoch, attention.get("mode")) != expected:
            raise ValueError(
                f"{role} expects (epoch, coarse attention) {expected}, got {(epoch, attention)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "train", "resume", "validation", "test")
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--autoencoder", type=Path, required=True)
    parser.add_argument(
        "--model", choices=("deterministic", "diffusion"), default="diffusion"
    )
    parser.add_argument("--rope", choices=("off", "on"), default="off")
    parser.add_argument(
        "--representation", choices=("original", "plain", "unified"), required=True
    )
    parser.add_argument("--ensemble", type=int, choices=(1, 8), default=1)
    parser.add_argument(
        "--reuse-run",
        type=Path,
        help="Completed historical original DiT training directory",
    )
    parser.add_argument(
        "--reuse-artifacts", type=Path, help="The cache recorded by that historical run"
    )
    args = parser.parse_args()
    historical = args.reuse_run is not None
    if historical != (args.reuse_artifacts is not None):
        parser.error("--reuse-run and --reuse-artifacts must be supplied together")
    if historical and (
        args.action not in ("validation", "test")
        or (args.representation, args.rope, args.model)
        != ("original", "off", "diffusion")
    ):
        parser.error(
            "Historical reuse applies only to evaluation of the original no-RoPE diffusion arm"
        )
    if args.ensemble != 1 and (
        args.model != "diffusion" or args.action not in ("validation", "test")
    ):
        parser.error("--ensemble 8 applies to diffusion evaluation")
    export_path = args.autoencoder.expanduser().resolve(strict=True)
    export = torch.load(export_path, map_location="cpu", weights_only=True)
    if args.representation == "unified":
        arch = export.get("arch", {})
        if (
            export.get("format") != PERSONAL_AE_FORMAT
            or export.get("dataset_revision") != DATA_REVISION
            or export.get("test_accessed") is not False
            or arch.get("cond_norm") != "layernorm"
            or "cond_scale_init" not in arch
            or (arch.get("coarse_attention") or {}).get("mode") != "plain"
            or arch.get("latent_node_features") != 4
            or arch.get("fnns_width") != 512
        ):
            raise ValueError(
                f"Expected the unified {DATASET} UVP export for this dataset revision"
            )
    validate_export(export, args.representation)
    mesh = "native"
    dataset_root = args.root.resolve() / DATASET
    role_root = dataset_root / args.representation
    data = prepare_data(dataset_root, role_root, args.raw.resolve(), export)
    artifacts = (
        args.reuse_artifacts.resolve(strict=True)
        if historical
        else role_root / "latents"
    )
    with DirectoryLock(str(artifacts) + ".prepare", wait=True):
        if not artifacts.exists():
            with tempfile.TemporaryDirectory(dir=role_root) as temporary:
                candidate = Path(temporary) / "latents"
                prepare(data, export_path, candidate, "cuda:0", train_frames=65)
                candidate.rename(artifacts)
    identity = load_artifacts(artifacts, Dataset(*paths(data)), autoencoder=export_path)
    if (identity["train_frames"], identity["dit_train_frames"]) != ([0, 64], [0, 64]):
        raise ValueError("Rebuild the latent cache using frames 0 through 64")
    config = json.loads((ROOT / "configs/mesh_4gpu.json").read_text())
    config["model_type"] = args.model
    if args.rope == "on":
        model = config["model"]
        model["spatial_wavelengths"] = calibration(
            artifacts, identity, model["width"] // model["heads"]
        )
    arm = args.model + ("-rope" if args.rope == "on" else "")
    config_file = role_root / "configs" / (arm + ".json")
    publish(config_file, config)
    load_config(config_file)
    run = (
        args.reuse_run.resolve(strict=True) if historical else role_root / "runs" / arm
    )
    if args.action == "prepare":
        print(artifacts, config_file, flush=True)
        return
    launch = ("--standalone", "--nnodes=1", "--nproc-per-node=4", "--module")
    if args.action in ("train", "resume"):
        resume = ["--resume"] if args.action == "resume" else []
        module(
            "torch.distributed.run",
            *launch,
            "graph_dit.train",
            "--config",
            config_file,
            "--data-dir",
            data,
            "--artifacts",
            artifacts,
            "--stage-end-updates",
            250000,
            "--output-dir",
            run,
            "--device",
            "cuda",
            *resume,
        )
        if args.representation != "unified":
            return
        args.action = "test"
    test_args = ["--historical"] if historical else []
    if args.action == "test":
        test_dir = role_root / "test_data"
        module(
            "scripts.download_test",
            "--dataset",
            DATASET,
            "--raw-root",
            args.raw.resolve(),
        )
        module(
            "mgn_data.prepare_test",
            "--dataset",
            DATASET,
            "--raw-dir",
            args.raw.resolve() / "cylinder_flow",
            "--output-dir",
            test_dir,
            "--train-manifest",
            paths(data)[1],
            "--frames",
            65,
        )
        test_args.extend(["--test-dir", test_dir])
    method = arm + ("-k8" if args.ensemble == 8 else "")
    module(
        "torch.distributed.run",
        *launch,
        "graph_dit.mesh_evaluate",
        "--config",
        config_file,
        "--artifacts",
        artifacts,
        "--data",
        data,
        "--run",
        run,
        "--split",
        args.action,
        "--ensemble",
        args.ensemble,
        "--representation",
        args.representation,
        "--mesh",
        mesh,
        "--method",
        method,
        "--output",
        role_root / "reports" / method / args.action,
        *test_args,
    )


if __name__ == "__main__":
    main()
