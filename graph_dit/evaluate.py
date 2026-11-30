"""Initial-frame-only joint64 prediction, shared physical scoring and selection."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import time
from pathlib import Path

import numpy as np
import torch

from dgn4cfd.cylinderflow_data import (
    CylinderFlowH5Dataset,
    CylinderFlowNormalization,
    build_cylinderflow_transform,
)
from dgn4cfd.graph_distance import unweighted_shortest_path_hops
from dgn4cfd.nn.diffusion.graph_window_codec import FrozenUVPLatentCodec
from dgn4cfd.nn.diffusion.models.graph_video_dit import GraphVideoDiT
from .models import build_model
from . import EVALUATOR_VERSION
from .data import Dataset
from .metrics import compute_metrics, summarize_trajectories
from .predictions import save_prediction, writeback_velocity, boundary_metrics
from .representation import paths, load_artifacts, validate_model_representation
from .runtime import (
    append_json,
    autocast,
    load_checkpoint,
    monitor_indices,
    synchronize,
    write_csv,
    write_json,
)
from .performance import seed_draw


class Predictor:
    """Keep only the initial state and static mesh available to the neural predictor."""

    def __init__(
        self,
        model: GraphVideoDiT,
        artifacts: Path,
        data_dir: Path,
        device: torch.device,
        precision: str = "fp32",
        *,
        debug: bool = False,
        sampling_steps: int = 20,
        inference_only: bool = False,
    ):
        self.model, self.device, self.precision = model, device, precision
        if not 2 <= sampling_steps <= model.diffusion_steps:
            raise ValueError("sampling steps must be between 2 and diffusion_steps")
        self.sampling_steps = sampling_steps
        self.data = Dataset(*paths(data_dir), debug=debug)
        self.identity = load_artifacts(
            artifacts, self.data, inference_only=inference_only
        )
        validate_model_representation(model.architecture(), self.identity)
        self.codec = FrozenUVPLatentCodec(
            str(artifacts / "autoencoder.pt"), device=device
        )
        self.normalization = CylinderFlowNormalization.from_manifest(paths(data_dir)[1])
        self.graphs = CylinderFlowH5Dataset(
            paths(data_dir)[0], manifest_path=paths(data_dir)[1]
        )
        self.transforms = build_cylinderflow_transform(paths(data_dir)[1]).transforms
        self.static_graphs = {}
        self.static_hops = {}

    def use_test_data(self, directory: Path, *, expected_frames: int = 65) -> None:
        """Keep frozen Train normalization and transforms for Test geometry."""
        from mgn_data.test_data import TestData

        data = TestData(directory, "cylinderflow", expected_frames=expected_frames)
        data.bind_training_manifest(self.data.manifest)
        self.data = data
        self.graphs = CylinderFlowH5Dataset(
            data.dataset, manifest_path=data.manifest_file
        )
        self.static_graphs.clear()
        self.static_hops.clear()

    def load_case(self, index: int) -> dict:
        initial = self.data.initial(index)
        if index not in self.static_graphs:
            graph = self.graphs.get_sequence(index, n_in=1)
            # Static edge scaling, boundary labels, mesh hierarchy; normalize UVP inside predict.
            for ordinal in (0, 2, 3):
                graph = self.transforms[ordinal](graph)
            self.static_graphs[index] = graph
            self.static_hops[index] = torch.from_numpy(
                unweighted_shortest_path_hops(
                    graph.edge_index_3, num_nodes=int(graph.pos_3.shape[0])
                )
            )
        return {
            **initial,
            "trajectory_index": int(index),
            "static_graph": self.static_graphs[index],
            "static_hops": self.static_hops[index],
        }

    @torch.no_grad()
    def predict(
        self,
        sample: dict,
        sampling_seed: int | None = None,
        *,
        diagnostics: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if "target" in sample or "field" in sample:
            raise ValueError(
                "predict accepts only physical initial state and static mesh"
            )
        graph = deepcopy(sample["static_graph"])
        graph.target = torch.from_numpy(
            np.asarray(sample["initial"], dtype=np.float32).copy()
        )
        graph = self.transforms[1](graph)
        graph = self.transforms[4](graph)
        graph.to(self.device)
        # The frozen VGAE retains FP32 arithmetic for both quality and matched timing.
        first, context = self.codec.encode_context(graph, graph.field)
        hops = sample["static_hops"].to(self.device).unsqueeze(0)
        generator = (
            None
            if sampling_seed is None
            else torch.Generator(device=self.device).manual_seed(sampling_seed)
        )
        with autocast(self.device, self.precision):
            future = self.model.sample(
                first[None, None],
                context.node_context[None],
                context.positions[None],
                graph_hops=hops,
                generator=generator,
                sampling_steps=self.sampling_steps,
            )
        fields = [np.asarray(sample["initial"], dtype=np.float32)]
        for raw_latent in future[0]:
            decoded = self.codec.autoencoder.decode(
                deepcopy(context.physical_graph),
                raw_latent.float(),
                [value.clone() for value in context.c_latent_list],
                [value.clone() for value in context.e_latent_list],
                [value.clone() for value in context.edge_index_list],
                [value.clone() for value in context.batch_list],
                None,
                None,
            )
            fields.append(self.normalization.denormalize(decoded).float().cpu().numpy())
        pre_boundary = np.stack(fields)
        if not diagnostics:
            mask = np.isin(sample["node_type"], (4, 6))
            pre_boundary[1:, mask, :2] = sample["initial"][None, mask, :2]
            return pre_boundary, None
        prediction = writeback_velocity(
            pre_boundary, sample["initial"], sample["node_type"]
        )
        return prediction, pre_boundary


def evaluate_model(
    predictor: Predictor,
    indices: tuple[int, ...],
    seeds: list[int],
    output: Path,
    provenance: dict,
    *,
    fail_on_runtime_error: bool = False,
    resume: bool = False,
) -> dict:
    output.mkdir(parents=True, exist_ok=resume)
    expected_identity = {
        **provenance,
        "indices": list(indices),
        "sampling_seeds": seeds,
    }
    identity_file = output / "identity.json"
    if (
        identity_file.exists()
        and json.loads(identity_file.read_text()) != expected_identity
    ):
        raise ValueError("evaluation resume identity mismatch")
    write_json(
        output / "identity.json",
        {**provenance, "indices": list(indices), "sampling_seeds": seeds},
    )
    completed_file = output / "completed_cases.json"
    rows = (
        json.loads(completed_file.read_text())
        if resume and completed_file.exists()
        else []
    )
    completed = {(row["trajectory_index"], row["seed"]) for row in rows}
    if len(completed) != len(rows) or any(
        not (output / row["prediction_file"]).is_file() for row in rows
    ):
        raise ValueError("invalid completed evaluation records")
    started = time.perf_counter()
    for index in indices:
        sample = predictor.load_case(index)
        for label in seeds:
            if (index, label) in completed:
                continue
            actual_seed = seed_draw(index, label)
            error = None
            synchronize(predictor.device)
            begin = time.perf_counter()
            try:
                prediction, pre = predictor.predict(sample, actual_seed)
            except (RuntimeError, FloatingPointError) as failure:
                if fail_on_runtime_error and isinstance(failure, RuntimeError):
                    write_json(
                        output / "evaluation_failure.json",
                        {
                            **provenance,
                            "trajectory_index": index,
                            "sampling_label": label,
                            "error": f"{type(failure).__name__}: {failure}",
                        },
                    )
                    raise
                error = f"{type(failure).__name__}: {failure}"
                prediction = np.full(
                    (65, len(sample["points"]), 3), np.nan, dtype=np.float32
                )
                prediction[0] = sample["initial"]
                pre = prediction.copy()
                if predictor.device.type == "cuda":
                    torch.cuda.empty_cache()
            synchronize(predictor.device)
            seconds = time.perf_counter() - begin
            # Read future reference only after inference has finished.
            target = predictor.data.evaluation(index)["field"]
            metrics = compute_metrics(
                prediction,
                target,
                sample["points"],
                sample["cells"],
                sample["node_type"],
                0.08,
            )
            metrics.update(
                boundary_metrics(
                    prediction, pre, sample["initial"], sample["node_type"]
                )
            )
            primary = metrics.get("uv_relative_rmse")
            metrics["finite"] = bool(
                metrics.get("finite") and primary is not None and np.isfinite(primary)
            )
            filename = (
                output / "predictions" / f"trajectory_{index:04d}_seed{label}.npz"
            )
            save_prediction(
                filename,
                prediction=prediction,
                pre_boundary=pre,
                target=target,
                points=sample["points"],
                cells=sample["cells"],
                node_type=sample["node_type"],
                trajectory_index=index,
                seed=label,
                provenance={**provenance, "prng_seed": actual_seed, "failure": error},
            )
            row = {
                "trajectory_index": index,
                "seed": label,
                "prng_seed": actual_seed,
                **metrics,
                "inference_seconds": seconds,
                "error": error,
                "prediction_file": str(filename.relative_to(output)),
            }
            rows.append(row)
            if resume:
                from .ddp_train import atomic_rows

                write_json(completed_file, rows)
                atomic_rows(output / "case_metrics.jsonl", rows)
            else:
                append_json(output / "case_metrics.jsonl", row)
    if resume:
        write_json(completed_file, rows)
    summary = summarize_trajectories(rows)
    summary.update(
        evaluator=EVALUATOR_VERSION,
        elapsed_seconds=time.perf_counter() - started,
        indices=list(indices),
        sampling_seeds=seeds,
        provenance=provenance,
    )
    write_json(output / "summary.json", summary)
    write_csv(output / "case_metrics.csv", rows)
    write_csv(output / "trajectory_metrics.csv", summary["trajectory_metrics"])
    write_json(
        output / "failures.json",
        {"failures": [row for row in rows if not row["finite"]]},
    )
    return summary


def load_selected(
    checkpoint_file: Path,
    artifacts: Path,
    weights: str,
    *,
    inference_only: bool = False,
) -> tuple[GraphVideoDiT, dict]:
    checkpoint = load_checkpoint(checkpoint_file)
    identity = load_artifacts(
        artifacts, config=checkpoint["config"], inference_only=inference_only
    )
    if checkpoint.get("format") not in {
        "graph_dit.h1_b1.training.v1",
        "graph_dit.h1_ddp.training.v2",
        "graph_dit.inference.v1",
    }:
        raise ValueError("unsupported standalone training checkpoint")
    if checkpoint["artifact_id"] != identity["artifact_id"]:
        raise ValueError("checkpoint and prepared representation differ")
    model = build_model(checkpoint["config"])
    if checkpoint["format"] == "graph_dit.inference.v1":
        if checkpoint.get("representation_id") != identity["representation_id"]:
            raise ValueError(
                "inference checkpoint representation differs from artifacts"
            )
        if weights != checkpoint["weights"]:
            raise ValueError("requested weights differ from the inference export")
        state = checkpoint["model"]
    else:
        state = checkpoint["model"] if weights == "raw" else checkpoint["ema"][weights]
    model.load_state_dict(state, strict=True)
    return model.eval(), checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--scope", choices=("monitor", "validation", "test"), default="validation"
    )
    parser.add_argument("--test-data-dir", type=Path)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--ensemble-size", type=int, default=1)
    args = parser.parse_args()
    if (args.scope == "test") != (args.test_data_dir is not None):
        parser.error("--scope test requires --test-data-dir; other scopes must omit it")
    if args.ensemble_size < 1:
        parser.error("ensemble-size must be positive")
    selected = json.loads((args.run / "selection.json").read_text())
    if not selected.get("complete_stage"):
        raise ValueError(
            "finish the allocated stage before evaluating its selected checkpoint"
        )
    model, checkpoint = load_selected(
        args.run / selected["checkpoint"], args.artifacts, selected["weights"]
    )
    device = torch.device(args.device)
    from .train import configure_runtime

    configure_runtime(device, checkpoint["config"]["training"]["precision"])
    model.to(device)
    predictor = Predictor(
        model,
        args.artifacts,
        args.data_dir,
        device,
        checkpoint["config"]["training"]["precision"],
        sampling_steps=args.sampling_steps,
    )
    training_identity = predictor.data.identity()
    if args.scope == "test":
        predictor.use_test_data(args.test_data_dir)
    indices = predictor.data.splits["test" if args.scope == "test" else "validation"]
    if args.scope == "monitor":
        indices = monitor_indices(indices)
    evaluated_predictor = predictor
    if args.ensemble_size > 1:
        from .pareto_run import EnsemblePredictor

        evaluated_predictor = EnsemblePredictor(predictor, args.ensemble_size)
    evaluate_model(
        evaluated_predictor,
        indices,
        [0] if args.ensemble_size > 1 else [0, 1, 2],
        args.output_dir,
        {
            "checkpoint_id": checkpoint["checkpoint_id"],
            "training_seed": checkpoint["config"]["seed"],
            "weights": selected["weights"],
            "update": checkpoint["update"],
            "config": checkpoint["config"],
            "artifact_id": checkpoint["artifact_id"],
            "scope": args.scope,
            "test_accessed": args.scope == "test",
            "training_data_identity": training_identity,
            "evaluation_data_identity": predictor.data.identity(),
            "sampling_steps": args.sampling_steps,
            "ensemble_size": args.ensemble_size,
            "aggregation": "physical ensemble mean"
            if args.ensemble_size > 1
            else "three independent samples scored separately",
        },
    )


if __name__ == "__main__":
    main()
