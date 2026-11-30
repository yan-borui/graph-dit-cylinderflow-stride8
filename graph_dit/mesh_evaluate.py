"""Score fixed endpoint weights on the complete split with one trajectory per rank at a time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mesh_scores import publish, write_case, write_identity
from .config import load_config
from .distributed import Context
from .evaluate import Predictor, load_selected
from .mesh_experiment import DATASET
from .metrics import compute_metrics
from .performance import seed_draw
from .train import configure_runtime


def forecast(predictor: Predictor, sample: dict, label: int, size: int) -> np.ndarray:
    """K8 averages decoded physical fields; K1 returns one unaveraged draw."""
    total = None
    for member in range(size):
        seed = seed_draw(sample["trajectory_index"], label * size + member)
        field, _ = predictor.predict(sample, seed)
        if size == 1:
            return field
        if total is None:
            total = field.astype(np.float64)
        else:
            total += field
    return (total / size).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "artifacts", "data", "run", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--ensemble", required=True, choices=(1, 8), type=int)
    for flag in ("representation", "mesh", "method"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    ctx = Context(4, "cuda")
    try:
        configure_runtime(ctx.device, "fp32", allow_distributed=True)
        config = load_config(args.config)
        weights = "ema_0.999"
        file = args.run / "checkpoints/update_000250000.pt"
        model, checkpoint = load_selected(file, args.artifacts, weights)
        observed = checkpoint["config"]
        if args.historical:
            # Fixed-endpoint scoring permits a different monitor cadence or name;
            # all data-exposure, optimizer, schedule, EMA and architecture settings must match.
            keys = ("seed", "model", "training", "distributed", "window_schedule")
            matched = (
                all(observed.get(k) == config.get(k) for k in keys)
                and observed.get("model_type", "diffusion") == "diffusion"
                and checkpoint.get("sample_cursor") == 1_000_000
                and not checkpoint.get("debug", False)
            )
        else:
            matched = observed == config
        if checkpoint["update"] != 250000 or not matched or config["seed"] != 0:
            raise ValueError(
                "Expected the requested seed-0 configuration at update 250000"
            )
        del checkpoint
        deterministic = config["model_type"] == "deterministic"
        if deterministic and args.ensemble != 1:
            raise ValueError("Deterministic inference runs once")
        sampling = "deterministic" if deterministic else f"S6/K{args.ensemble}"
        labels = [0, 1, 2] if not deterministic and args.ensemble == 1 else [0]
        predictor = Predictor(
            model.to(ctx.device),
            args.artifacts,
            args.data,
            ctx.device,
            "fp32",
            sampling_steps=6,
        )
        if args.test_dir:
            predictor.use_test_data(args.test_dir)
        indices = tuple(predictor.data.splits[args.split])
        if len(indices) != 100 or len(set(indices)) != 100:
            raise ValueError(
                "The complete official split must contain exactly 100 trajectories"
            )

        def identify():
            write_identity(
                args.output,
                dataset=DATASET,
                mesh=args.mesh,
                split=args.split,
                method=args.method,
                labels=labels,
                sampling=sampling,
                checkpoint=str(file.resolve()),
                representation=args.representation,
                representation_id=predictor.identity["representation_id"],
                artifact_id=predictor.identity["artifact_id"],
                weights=weights,
                update=250000,
                seed=0,
                config=observed,
                historical=args.historical,
                dataset_revision=predictor.identity["dataset_revision"],
                trajectory_indices=list(indices),
            )

        ctx.primary_call(identify)

        def evaluate():
            for ordinal in range(ctx.rank, len(indices), ctx.world):
                index = indices[ordinal]
                sample = predictor.load_case(index)
                for label in labels:
                    case_file = args.output / "cases" / f"{ordinal:04d}-{label}.json"
                    if case_file.exists():
                        continue
                    try:
                        prediction = forecast(predictor, sample, label, args.ensemble)
                        target = predictor.data.evaluation(index)["field"]
                        metrics = compute_metrics(
                            prediction,
                            target,
                            sample["points"],
                            sample["cells"],
                            sample["node_type"],
                            0.08,
                        )
                        valid = bool(
                            metrics.get("finite")
                            and np.isfinite(metrics["uv_relative_rmse"])
                        )
                        row = {"finite": valid}
                        if valid:
                            row.update(
                                uv_relative_rmse=metrics["uv_relative_rmse"],
                                frame_uv=metrics["per_frame_uv_relative_rmse"][1:],
                            )
                    except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
                        row = {"finite": False, "failure": str(exc)}
                        torch.cuda.empty_cache()
                    row.update(
                        source_index=ordinal,
                        split=args.split,
                        mesh=args.mesh,
                        trajectory_index=index,
                    )
                    write_case(args.output, label, row)
                predictor.static_graphs.pop(index, None)
                predictor.static_hops.pop(index, None)

        ctx.all_call(evaluate)

        def finish():
            cases = [
                json.loads(file.read_text())
                for file in sorted((args.output / "cases").glob("*.json"))
            ]
            if len(cases) != 100 * len(labels):
                raise ValueError("Unexpected evaluation population")
            failures = sum(not case["finite"] for case in cases)
            publish(
                args.output / "summary.json",
                {
                    "cases": len(cases),
                    "failed": failures,
                    "mean_trajectory_uv": None
                    if failures
                    else float(np.mean([c["uv_relative_rmse"] for c in cases])),
                },
            )

        ctx.primary_call(finish)
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
