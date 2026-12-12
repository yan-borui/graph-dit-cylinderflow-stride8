"""Prepare and launch the matched 1+64 experiment on a shared filesystem."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from mesh_scores import publish
from .config import load_config
from .data import DATA_REVISION, Dataset
from .representation import PERSONAL_AE_FORMAT
from .portable_lock import DirectoryLock
from .representation import load_artifacts, paths, prepare

DATASET = "airfoil"
ROOT = Path(__file__).resolve().parents[1]


def module(name: str, *args: object) -> None:
    subprocess.run([sys.executable, "-m", name, *map(str, args)], cwd=ROOT, check=True)


def prepare_data(dataset_root: Path, raw: Path) -> Path:
    data = dataset_root / "data"
    options = ["--offline"] if os.environ.get("AIRFOIL_OFFLINE") == "1" else []
    module("airfoil_data.ensure", "--raw-dir", raw, "--output-dir", data, *options)
    return data


def validate_export(export: dict) -> None:
    if not export.get("representation_id"):
        raise ValueError(
            "A VGAE dit_autoencoder.pt with a representation ID is required"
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
        "--representation", choices=("native", "unified"), default="native"
    )
    parser.add_argument("--ensemble", type=int, choices=(1, 8), default=1)
    args = parser.parse_args()
    if args.rope != "off":
        parser.error("Airfoil uses the original spatial encoding")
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
    validate_export(export)
    from airfoil_data.mesh import VARIANT

    mesh = VARIANT
    role_root = args.root.resolve() / DATASET / mesh
    data = prepare_data(role_root, args.raw.resolve())
    if args.representation == "unified":
        role_root = role_root / "unified"
        role_root.mkdir(exist_ok=True)
    artifacts = role_root / "latents"
    with DirectoryLock(str(artifacts) + ".prepare", wait=True):
        if not artifacts.exists():
            with tempfile.TemporaryDirectory(dir=role_root) as temporary:
                candidate = Path(temporary) / "latents"
                prepare(data, export_path, candidate, "cuda:0")
                candidate.rename(artifacts)
    identity = load_artifacts(artifacts, Dataset(*paths(data)), autoencoder=export_path)
    if (identity["train_frames"], identity["dit_train_frames"]) != ([0, 64], [0, 64]):
        raise ValueError("Rebuild the latent cache using frames 0 through 64")
    config = json.loads((ROOT / "configs/mesh_4gpu.json").read_text())
    config["model_type"] = args.model
    arm = args.model
    config_file = role_root / "configs" / (arm + ".json")
    publish(config_file, config)
    load_config(config_file)
    run = role_root / "runs" / arm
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
    test_args = []
    if args.action == "test":
        test_dir = role_root / "test_data"
        from airfoil_data.official_split import prepare_test

        prepare_test(args.raw.resolve(), data, test_dir)
        test_args = ["--test-dir", test_dir]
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
