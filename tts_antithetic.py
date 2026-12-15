"""Compare independent and antithetic DDIM on the frozen Ellipse endpoint."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from graph_dit.distributed import Context
from graph_dit.evaluate import Predictor, load_selected
from graph_dit.metrics import compute_metrics
from graph_dit.performance import seed_draw
from graph_dit.train import configure_runtime
from mesh_scores import publish

SCORES = (
    "uv_relative_rmse",
    "frame24_uv_relative_rmse",
    "frame48_uv_relative_rmse",
    "frame64_uv_relative_rmse",
    "divergence_rmse",
    "vorticity_rmse",
    "energy_relative_rmse",
    "enstrophy_relative_rmse",
    "pressure_gauge_free_rmse",
    "ellipse_surface_uv_rmse",
)


def denoise(
    predictor: Predictor,
    first: torch.Tensor,
    context,
    hops: torch.Tensor,
    noise: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """GraphVideoDiT.sample with caller-supplied standard Gaussian initial states."""
    model = predictor.model
    batch = noise.shape[0]
    z0 = (
        model.normalise_latent(first[None, None]).expand(batch, -1, -1, -1).contiguous()
    )
    nodes = context.node_context[None].expand(batch, -1, -1).contiguous()
    pos = context.positions[None].expand(batch, -1, -1).contiguous()
    graph_hops = hops.expand(batch, -1, -1).contiguous()
    schedule = (
        torch.linspace(model.diffusion_steps - 1, 0, steps, device=noise.device)
        .round()
        .long()
        .tolist()
    )
    x = noise
    for i, t in enumerate(schedule):
        times = torch.full((batch,), t, dtype=torch.long, device=x.device)
        eps = model(z0, x, times, nodes, pos, graph_hops=graph_hops)
        a = model.alpha_bar[t].to(x.dtype)
        clean = (x - (1 - a).sqrt() * eps) / a.sqrt().clamp_min(
            torch.finfo(x.dtype).eps
        )
        if i == len(schedule) - 1:
            return model.denormalise_latent(clean)
        b = model.alpha_bar[schedule[i + 1]].to(x.dtype)
        x = b.sqrt() * clean + (1 - b).sqrt() * eps
    raise ValueError("Empty schedule")


def decode(
    predictor: Predictor, context, initial: np.ndarray, clip: torch.Tensor
) -> np.ndarray:
    """Decode all 64 frames without future boundary writeback."""
    fields = [initial]
    for z in clip:
        decoded = predictor.codec.autoencoder.decode(
            deepcopy(context.physical_graph),
            z.float(),
            [x.clone() for x in context.c_latent_list],
            [x.clone() for x in context.e_latent_list],
            [x.clone() for x in context.edge_index_list],
            [x.clone() for x in context.batch_list],
            None,
            None,
        )
        fields.append(
            predictor.normalization.denormalize(decoded).float().cpu().numpy()
        )
    return np.stack(fields)


@torch.no_grad()
def forecast(
    predictor: Predictor, sample: dict, seeds: list[int], args: argparse.Namespace
) -> dict[str, np.ndarray]:
    """Share the first half of the draws across both estimates."""
    if "target" in sample or "field" in sample:
        raise ValueError("Expected initial state and static mesh only")
    initial = np.asarray(sample["initial"], dtype=np.float32)
    graph = deepcopy(sample["static_graph"])
    graph.target = torch.from_numpy(initial.copy())
    graph = predictor.transforms[1](graph)
    graph = predictor.transforms[4](graph)
    graph.to(predictor.device)
    first, context = predictor.codec.encode_context(graph, graph.field)
    hops = sample["static_hops"].to(predictor.device).unsqueeze(0)
    model = predictor.model
    noise = torch.cat(
        [
            torch.randn(
                (1, model.future_frames, first.shape[0], model.latent_features),
                device=first.device,
                dtype=first.dtype,
                generator=torch.Generator(device=first.device).manual_seed(seed),
            )
            for seed in seeds
        ]
    )
    half = args.k // 2
    shared = noise[:half]
    result = {}
    total = None
    for name, block in (
        ("shared", shared),
        ("independent", noise[half:]),
        ("paired", -shared),
    ):
        if name != "shared":
            total = common.copy() if args.space == "physical" else common.clone()
        for chunk in block.split(args.batch):
            clips = denoise(predictor, first, context, hops, chunk, args.steps)
            for clip in clips:
                item = (
                    decode(predictor, context, initial, clip).astype(np.float64)
                    if args.space == "physical"
                    else clip.double()
                )
                if total is None:
                    total = item
                else:
                    total += item
        if name == "shared":
            common = total
        elif args.space == "physical":
            result[name] = (total / args.k).astype(np.float32)
        else:
            result[name] = decode(predictor, context, initial, (total / args.k).float())
    return result


def summarize(output: Path, indices: list[int]) -> dict:
    rows = [
        json.loads((output / "cases" / f"{i:04d}.json").read_text()) for i in indices
    ]
    if [r["trajectory_index"] for r in rows] != indices:
        raise ValueError("Case identity mismatch")
    failed = [r["trajectory_index"] for r in rows if not r["finite"]]
    summary = dict(cases=len(rows), failed=len(failed), failed_indices=failed)
    if not failed:
        for arm in ("independent", "paired"):
            summary[arm] = {
                key: float(np.mean([r[arm][key] for r in rows])) for key in SCORES
            }
        gain = np.array([r["gain_pp"] for r in rows])
        boot = np.random.default_rng(0).choice(gain, (10000, len(rows))).mean(axis=1)
        summary.update(
            mean_gain_pp=float(gain.mean()),
            improved=int((gain > 0).sum()),
            worse=int((gain < 0).sum()),
            worst_index=indices[int(gain.argmin())],
            worst_gain_pp=float(gain.min()),
            bootstrap_95_pp=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    publish(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, type=Path, help="Directory containing ellipse/"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--space", choices=("physical", "latent"), default="physical")
    parser.add_argument("--k", type=int, choices=(2, 4, 8, 16), default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    dataset = args.root.resolve() / "ellipse"
    role = dataset / "native"
    file = role / "runs/diffusion/checkpoints/update_000250000.pt"
    artifacts = role / "latents"
    ctx = Context(4, "cuda")
    try:
        configure_runtime(ctx.device, "fp32", allow_distributed=True)
        model, checkpoint = load_selected(file, artifacts, "ema_0.999")
        cfg = checkpoint["config"]
        if (
            checkpoint["update"] != 250000
            or cfg["model_type"] != "diffusion"
            or cfg["protocol"] != "graph_dit.ellipse.mesh65.v1"
            or cfg["seed"] != 0
        ):
            parser.error("Expected the Ellipse seed-0 diffusion endpoint at 250k")
        del checkpoint
        if not 2 <= args.steps <= model.diffusion_steps or args.batch < 1:
            parser.error("Invalid steps or batch size")
        predictor = Predictor(
            model.to(ctx.device),
            artifacts,
            dataset / "data",
            ctx.device,
            "fp32",
            sampling_steps=args.steps,
        )
        indices = [int(i) for i in predictor.data.splits[args.split]]
        if len(indices) != 100 or len(set(indices)) != 100:
            raise ValueError("Expected the complete 100-trajectory split")
        out = args.output.resolve()
        identity = dict(
            method="ellipse-antithetic-ddim",
            checkpoint=str(file),
            weights="ema_0.999",
            artifact_id=predictor.identity["artifact_id"],
            representation_id=predictor.identity["representation_id"],
            dataset_revision=predictor.identity["dataset_revision"],
            split=args.split,
            indices=indices,
            steps=args.steps,
            k=args.k,
            space=args.space,
            batch=args.batch,
            seed=0,
            eta=0,
            temperature=1,
        )
        ctx.primary_call(lambda: publish(out / "identity.json", identity))

        def evaluate() -> None:
            for index in indices[ctx.rank :: ctx.world]:
                dest = out / "cases" / f"{index:04d}.json"
                if dest.exists():
                    continue
                seeds = [seed_draw(index, i) for i in range(args.k)]
                row = dict(
                    trajectory_index=index,
                    independent_seeds=seeds,
                    paired_base_seeds=seeds[: args.k // 2],
                    finite=True,
                )
                try:
                    sample = predictor.load_case(index)
                    predictions = forecast(predictor, sample, seeds, args)
                    target = predictor.data.evaluation(index)["field"]
                    for name, field in predictions.items():
                        metrics = compute_metrics(
                            field,
                            target,
                            sample["points"],
                            sample["cells"],
                            sample["node_type"],
                            0.15,
                        )
                        if not metrics["finite"] or not all(
                            metrics[key] is not None and np.isfinite(metrics[key])
                            for key in SCORES
                        ):
                            raise FloatingPointError(name)
                        row[name] = {key: float(metrics[key]) for key in SCORES}
                        row[name]["frame_uv"] = np.asarray(
                            metrics["per_frame_uv_relative_rmse"][1:], dtype=float
                        ).tolist()
                    row["gain_pp"] = 100 * (
                        row["independent"]["uv_relative_rmse"]
                        - row["paired"]["uv_relative_rmse"]
                    )
                except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
                    row.update(finite=False, failure=str(exc))
                    torch.cuda.empty_cache()
                finally:
                    predictor.static_graphs.pop(index, None)
                    predictor.static_hops.pop(index, None)
                publish(dest, row)
                print(
                    f"rank {ctx.rank} trajectory {index} finite={row['finite']}",
                    flush=True,
                )

        ctx.all_call(evaluate)
        summary = ctx.primary_call(lambda: summarize(out, indices))
        if summary["failed"]:
            raise RuntimeError(
                "Incomplete evaluation. Inspect failed cases in the output."
            )
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
