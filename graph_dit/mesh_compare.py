"""Pair all official trajectories and report area-weighted UV errors in percent."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import fmean

BASELINES = ("mgn", "eagle", "aroma", "text2pde")


def read(file: Path):
    return json.loads(file.read_text(encoding="utf-8"))


def csv_file(file: Path, rows: list[dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=file.parent, encoding="utf-8", newline="", delete=False
    ) as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(out.name, file)


def mean_complete(values: list) -> float | None:
    return (
        fmean(values)
        if values and all(x is not None and math.isfinite(x) for x in values)
        else None
    )


def delta(a, b):
    return b - a if a is not None and b is not None else None


def reduce_cases(identity: dict, rows: list[dict]) -> dict:
    labels = identity["labels"]
    expected = {(index, label) for index in range(100) for label in labels}
    by_key = {(row["source_index"], row["sampling_label"]): row for row in rows}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError(
            f"Incomplete or duplicate case/seed pairs for {identity['method']}"
        )
    reduced = {}
    for index in range(100):
        draws = [by_key[index, label] for label in labels]
        if any(
            (r["split"], r["mesh"]) != (identity["split"], identity["mesh"])
            for r in draws
        ):
            raise ValueError("Case split or mesh differs from its provenance")
        ids = {r["trajectory_index"] for r in draws}
        if len(ids) != 1:
            raise ValueError(
                "Ensemble members refer to different physical trajectories"
            )
        good = all(r["finite"] for r in draws)
        if good and any(
            len(r["frame_uv"]) != 64
            or not all(
                math.isfinite(x) for x in [r["uv_relative_rmse"], *r["frame_uv"]]
            )
            for r in draws
        ):
            raise ValueError("Invalid finite case or future horizon")
        transfer = mean_complete([r.get("roundtrip_uv_relative_rmse") for r in draws])
        reduced[index] = (
            ids.pop(),
            100 * fmean(r["uv_relative_rmse"] for r in draws) if good else None,
            [100 * fmean(r["frame_uv"][f] for r in draws) for f in range(64)]
            if good
            else [None] * 64,
            None if transfer is None else 100 * transfer,
        )
    indices = [case[0] for case in reduced.values()]
    if (
        len(set(indices)) != 100
        or identity.get("trajectory_indices", indices) != indices
    ):
        raise ValueError("Case files disagree with the official trajectory population")
    return reduced


def arm(directory: Path, dataset: str, mesh: str, method: str, split: str):
    identity = read(directory / "identity.json")
    if (
        identity["dataset"],
        identity["mesh"],
        identity["method"],
        identity["split"],
        identity["forecast_frames"],
        identity["raw_trajectory_count"],
    ) != (dataset, mesh, method, split, [1, 64], 100):
        raise ValueError(f"Incompatible report {directory}")
    if method.startswith("diffusion"):
        sampling, labels = (
            ("S6/K8", [0]) if method.endswith("-k8") else ("S6/K1", [0, 1, 2])
        )
    elif method.startswith("deterministic"):
        sampling, labels = "deterministic", [0]
    else:
        sampling, labels = (
            identity["sampling"],
            ([0, 1, 2] if method in ("aroma", "text2pde") else [0]),
        )
    if (identity["sampling"], identity["labels"]) != (sampling, labels):
        raise ValueError(f"Unexpected sampling protocol in {directory}")
    if method not in BASELINES and (
        identity["weights"],
        identity["update"],
        identity["seed"],
    ) != ("ema_0.999", 250000, 0):
        raise ValueError(f"Wrong weights in {directory}")
    return identity, reduce_cases(
        identity, [read(p) for p in (directory / "cases").glob("*.json")]
    )


def native_baselines(
    manifest: Path, dataset: str, split: str, trajectory_ids: list
) -> dict:
    """Import native raw case records. An explicit manifest binds method, data, split and weights."""
    entries = read(manifest)
    if len(entries) != 4 or {entry["method"] for entry in entries} != set(BASELINES):
        raise ValueError(
            "Provide one complete entry for each of MGN, EAGLE, AROMA, Text2PDE"
        )
    id_to_ordinal = {key: i for i, key in enumerate(trajectory_ids)}
    output = {}
    for entry in entries:
        if (entry["dataset"], entry["split"], entry["forecast_frames"]) != (
            dataset,
            split,
            [1, 64],
        ):
            raise ValueError("External baseline dataset, split or horizon differs")
        if (
            not entry["sampling"]
            or not entry["checkpoint"]
            or not entry["labels"]
            or len(set(entry["labels"])) != len(entry["labels"])
        ):
            raise ValueError(
                "Provide checkpoint identity, sampling scheme and unique native labels"
            )
        file = manifest.parent / entry["records"]
        rows = (
            read(file)
            if file.suffix == ".json"
            else [
                json.loads(line)
                for line in file.read_text().splitlines()
                if line.strip()
            ]
        )
        identity = dict(entry, mesh="native")
        converted = []
        for row in rows:
            declared = row.get("evaluation_split", row.get("split"))
            if declared is not None and declared != split:
                raise ValueError(
                    f"Native record declares split {declared}, expected {split}"
                )
            if (
                row.get("dataset") in ("cylinderflow", "ellipse")
                and row["dataset"] != dataset
            ):
                raise ValueError("Native case and requested dataset disagree")
            index = row["trajectory_index"]
            if index not in id_to_ordinal:
                raise ValueError(
                    f"Native trajectory {index} is outside the requested split"
                )
            label = row.get(
                "evaluation_seed", row.get("seed", row.get("sampling_label"))
            )
            frame = row.get("per_frame_uv_relative_rmse", row.get("frame_uv", []))
            if "frame_uv" not in row and len(frame) == 65:
                frame = frame[1:]
            converted.append(
                dict(
                    row,
                    source_index=id_to_ordinal[index],
                    trajectory_index=index,
                    sampling_label=label,
                    mesh="native",
                    split=split,
                    frame_uv=frame,
                )
            )
        output[entry["method"]] = identity, reduce_cases(identity, converted)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("airfoil", "vgae", "rope", "full", "unified"))
    parser.add_argument(
        "--dataset", choices=("airfoil", "cylinderflow", "ellipse"), required=True
    )
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--representation", choices=("original", "plain", "native", "unified")
    )
    parser.add_argument("--mesh", choices=("fixed", "remesh"), default="fixed")
    parser.add_argument(
        "--full-rope",
        choices=("on", "off"),
        default="on",
        help="CylinderFlow/Ellipse full model",
    )
    parser.add_argument(
        "--external",
        type=Path,
        help="native baseline record manifest for CylinderFlow or Ellipse full comparison",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, split, study = args.dataset, args.split, args.study
    if (
        (study == "airfoil" and dataset != "airfoil")
        or (study == "vgae" and dataset != "cylinderflow")
        or (study == "rope" and dataset == "airfoil")
    ):
        parser.error("Study and dataset disagree")
    if study == "unified":
        if args.representation not in (None, "unified"):
            parser.error("The unified pair requires a unified export")
        args.representation = "unified"
        args.mesh = "remesh"
    rep = args.representation or ("native" if dataset != "cylinderflow" else None)
    if (
        dataset == "cylinderflow"
        and study in ("rope", "full")
        and rep not in ("original", "plain", "unified")
    ):
        parser.error("Specify the one selected CylinderFlow representation")
    if rep == "unified" and study in ("airfoil", "vgae"):
        parser.error("Use the unified study for the matched diffusion pair")
    if dataset != "cylinderflow" and rep not in ("native", "unified"):
        parser.error("Airfoil and Ellipse use their own native representations")
    base = args.root / dataset
    reports, pairs = {}, []

    def get(folder: str, method: str):
        mesh = folder if dataset == "airfoil" else "native"
        subdir = (
            "unified"
            if dataset == "airfoil" and rep == "unified" and method not in BASELINES
            else ""
        )
        item = arm(
            base / folder / subdir / "reports" / method / split,
            dataset,
            mesh,
            method,
            split,
        )
        if dataset != "airfoil" and item[0]["representation"] != folder:
            raise ValueError(f"Wrong representation role in {folder}")
        if rep == "unified" and method not in BASELINES:
            if item[0]["representation"] != rep or not all(
                item[0].get(k) for k in ("artifact_id", "representation_id")
            ):
                raise ValueError("Missing unified VGAE or latent cache identity")
        key = f"{folder}/{method}"
        reports[key] = item
        return key

    if study == "unified":
        folder = args.mesh if dataset == "airfoil" else rep
        pairs.append(
            ("diffusion_gain", get(folder, "diffusion"), get(folder, "deterministic"))
        )
    elif study == "airfoil":
        for method in ("diffusion", "deterministic", *BASELINES):
            pairs.append(
                (
                    method + "_remesh_minus_fixed",
                    get("fixed", method),
                    get("remesh", method),
                )
            )
        for mesh in ("fixed", "remesh"):
            pairs.append(
                (mesh + "_diffusion_gain", mesh + "/diffusion", mesh + "/deterministic")
            )
    elif study == "vgae":
        pairs.append(
            (
                "plain_minus_original",
                get("original", "diffusion"),
                get("plain", "diffusion"),
            )
        )
    elif study == "rope":
        for method in ("diffusion", "deterministic"):
            pairs.append(
                (
                    method + "_rope_minus_off",
                    get(rep, method),
                    get(rep, method + "-rope"),
                )
            )
        for suffix in ("", "-rope"):
            pairs.append(
                (
                    "diffusion_gain" + suffix,
                    rep + "/diffusion" + suffix,
                    rep + "/deterministic" + suffix,
                )
            )
    else:
        folder = args.mesh if dataset == "airfoil" else rep
        method = (
            "diffusion-k8"
            if dataset == "airfoil" or args.full_rope == "off"
            else "diffusion-rope-k8"
        )
        full = get(folder, method)
        if dataset == "airfoil":
            for baseline in BASELINES:
                pairs.append((baseline + "_minus_full", full, get(folder, baseline)))
        else:
            if not args.external:
                parser.error(
                    "--external must identify the four external native evaluations"
                )
            ids = [case[0] for case in reports[full][1].values()]
            reports.update(native_baselines(args.external, dataset, split, ids))
            pairs = [(m + "_minus_full", full, m) for m in BASELINES]

    dependencies = {}
    for identity, _ in reports.values():
        if "artifact_id" not in identity:
            continue
        group = (identity["mesh"], identity["representation"])
        binding = (identity["artifact_id"], identity["representation_id"])
        if dependencies.setdefault(group, binding) != binding:
            raise ValueError(
                "Matched dynamics arms must share one frozen VGAE and cache"
            )
    if study in ("airfoil", "vgae") and len({b[1] for b in dependencies.values()}) != 2:
        raise ValueError(
            "This study requires two independently identified representations"
        )
    summary, paired, frames = [], [], []
    for comparison, left, right in pairs:
        a, b = reports[left][1], reports[right][1]
        rows = []
        for i in range(100):
            if a[i][0] != b[i][0]:
                raise ValueError(f"Mismatched trajectory identities in {comparison}")
            row = dict(
                comparison=comparison,
                source_index=i,
                trajectory_index=a[i][0],
                left_uv_percent=a[i][1],
                right_uv_percent=b[i][1],
                delta_pp=delta(a[i][1], b[i][1]),
                left_roundtrip_percent=a[i][3],
                right_roundtrip_percent=b[i][3],
            )
            rows.append(row)
        paired.extend(rows)
        metrics = {
            k: mean_complete([r[k] for r in rows])
            for k in (
                "left_uv_percent",
                "right_uv_percent",
                "delta_pp",
                "left_roundtrip_percent",
                "right_roundtrip_percent",
            )
        }
        summary.append(
            dict(
                comparison=comparison,
                left=left,
                right=right,
                left_sampling=reports[left][0]["sampling"],
                right_sampling=reports[right][0]["sampling"],
                pairs=100,
                failed_pairs=sum(r["delta_pp"] is None for r in rows),
                **metrics,
            )
        )
        for f in range(64):
            x = mean_complete([v[2][f] for v in a.values()])
            y = mean_complete([v[2][f] for v in b.values()])
            frames.append(
                dict(
                    comparison=comparison,
                    frame=f + 1,
                    left_uv_percent=x,
                    right_uv_percent=y,
                    delta_pp=delta(x, y),
                )
            )
    if study == "airfoil":
        # A positive interaction means diffusion gains more after remeshing.
        gain = {}
        for mesh in ("fixed", "remesh"):
            name = mesh + "_diffusion_gain"
            gain[mesh] = {
                row["source_index"]: row["delta_pp"]
                for row in paired
                if row["comparison"] == name
            }
        interaction = []
        for index in range(100):
            a, b = gain["fixed"][index], gain["remesh"][index]
            interaction.append(
                dict(
                    comparison="change_in_diffusion_gain",
                    source_index=index,
                    trajectory_index=reports["fixed/diffusion"][1][index][0],
                    left_uv_percent=a,
                    right_uv_percent=b,
                    delta_pp=delta(a, b),
                    left_roundtrip_percent=None,
                    right_roundtrip_percent=None,
                )
            )
        paired.extend(interaction)
        summary[:6] = sorted(
            summary[:6],
            key=lambda row: (row["delta_pp"] is None, -(row["delta_pp"] or 0)),
        )
        summary.append(
            dict(
                comparison="change_in_diffusion_gain",
                left="fixed: deterministic minus diffusion",
                right="remesh: deterministic minus diffusion",
                left_sampling="matched",
                right_sampling="matched",
                pairs=100,
                failed_pairs=sum(row["delta_pp"] is None for row in interaction),
                left_uv_percent=mean_complete(list(gain["fixed"].values())),
                right_uv_percent=mean_complete(list(gain["remesh"].values())),
                delta_pp=mean_complete([row["delta_pp"] for row in interaction]),
                left_roundtrip_percent=None,
                right_roundtrip_percent=None,
            )
        )
        for frame in range(64):
            gains = [
                delta(
                    mean_complete(
                        [v[2][frame] for v in reports[mesh + "/diffusion"][1].values()]
                    ),
                    mean_complete(
                        [
                            v[2][frame]
                            for v in reports[mesh + "/deterministic"][1].values()
                        ]
                    ),
                )
                for mesh in ("fixed", "remesh")
            ]
            frames.append(
                dict(
                    comparison="change_in_diffusion_gain",
                    frame=frame + 1,
                    left_uv_percent=gains[0],
                    right_uv_percent=gains[1],
                    delta_pp=delta(*gains),
                )
            )
    from mesh_scores import publish

    publish(
        args.output / "inputs.json",
        {key: identity for key, (identity, _) in reports.items()},
    )
    csv_file(args.output / "summary.csv", summary)
    csv_file(args.output / "paired_trajectories.csv", paired)
    csv_file(args.output / "frame_curves.csv", frames)


if __name__ == "__main__":
    main()
