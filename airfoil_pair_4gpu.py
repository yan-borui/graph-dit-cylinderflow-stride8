"""Run from the Airfoil unified DiT repository root on one four-GPU node."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def read(file: Path) -> dict:
    return json.loads(file.read_text(encoding="utf-8"))


def launch(*args: str) -> None:
    print("+", *args, flush=True)
    subprocess.run(args, check=True)


def check_history(run: Path, config: dict, *, complete: bool) -> None:
    """Reject incompatible runs before resuming or reusing their endpoint."""
    if read(run / "config.json") != config:
        raise ValueError(f"Different training configuration in {run}")
    seen = set()
    for file in (run / "evaluation_records").glob("*.json"):
        row = read(file)
        if (
            row["scope"] != "validation100_monitor"
            or row["trajectory_count"] != 100
            or row["config"] != config
        ):
            raise ValueError(f"Expected matching full Val100 history in {file}")
        seen.add((row["update"], row["weights"]))
    if complete:
        required = {
            (step, weights)
            for step in range(12500, 250001, 12500)
            for weights in config["validation"]["weights"]
        }
        if not required.issubset(seen):
            raise ValueError(f"Missing Val100 evaluations in {run}")


def action_for(run: Path, config: dict) -> str:
    if not run.exists():
        return "train"
    if (run / ".run.lock.d").exists():
        raise RuntimeError(f"Run locked. Inspect the existing workers in {run}")
    status = run / "status.json"
    state = read(status) if status.exists() else {}
    done = state.get("state") == "complete" and state.get("update") == 250000
    check_history(run, config, complete=done)
    if done:
        # The official evaluator validates identity and skips saved cases.
        return "test"
    if not (run / "recovery_latest.pt").is_file():
        raise RuntimeError(f"No recovery checkpoint. Inspect existing run {run}")
    return "resume"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k8", action="store_true", help="Also score S6/K8 separately")
    args = parser.parse_args()
    for key in ("AUTOENCODER", "EXPERIMENT_ROOT"):
        if not Path(os.environ.get(key, "")).is_absolute():
            parser.error(f"Set {key} to an absolute path")
    if not Path(os.environ["AUTOENCODER"]).is_file():
        parser.error("AUTOENCODER must point to the frozen dit_autoencoder.pt")
    root = Path(os.environ["EXPERIMENT_ROOT"]).resolve()
    role = root / "airfoil/remesh/unified"
    launcher = "scripts/unified_4gpu.sh"
    if not Path(launcher).is_file():
        parser.error("Run from the feature/airfoil-unified-vgae-4gpu checkout")
    os.environ["AIRFOIL_MESH"] = "remesh"
    os.environ["PYTHONUNBUFFERED"] = "1"
    sys.path.insert(0, str(Path.cwd()))
    from graph_dit.config import load_config
    from graph_dit.portable_lock import DirectoryLock

    config = load_config("configs/mesh_4gpu.json")
    if (
        config["protocol"] != "graph_dit.airfoil.mesh65.v1"
        or config["distributed"]["world_size"] != 4
        or config["training"]["budget_updates"] != 250000
        or config["training"]["schedule_total_updates"] != 250000
        or config["seed"] != 0
        or config["validation"]["every_updates"] != 12500
        or config["validation"]["weights"] != ["raw", "ema_0.999", "ema_0.9999"]
        or config["validation"]["sampling_steps"] != 6
        or config["validation"]["selection"]
        != "validation100_complete_strict_uv_raw_ema"
        or config["validation"]["early_stopping"]["enabled"]
    ):
        parser.error("Expected the official four-GPU 250k Val100 configuration")
    arms = ("diffusion", "deterministic")
    splits = ("validation", "test")
    with DirectoryLock(root / "airfoil/pair.lock"):
        actions = {
            arm: action_for(role / "runs" / arm, dict(config, model_type=arm))
            for arm in arms
        }
        for arm in arms:
            # Both train and resume automatically score the fixed endpoint on Test100.
            launch("bash", launcher, arm, actions[arm])
            check_history(
                role / "runs" / arm, dict(config, model_type=arm), complete=True
            )
            launch("bash", launcher, arm, "validation")
        for split in splits:
            output = root / "airfoil" / f"paired-{split}"
            launch(
                sys.executable,
                "-m",
                "graph_dit.mesh_compare",
                "unified",
                "--dataset",
                "airfoil",
                "--mesh",
                "remesh",
                "--split",
                split,
                "--root",
                str(root),
                "--output",
                str(output),
            )
            print(output / "summary.csv", flush=True)
        if args.k8:
            for split in splits:
                launch("bash", launcher, "diffusion", split, "8")


if __name__ == "__main__":
    main()
