#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# != 1 )); then echo "Usage: bash scripts/dynamics_mesh.sh prepare|train|resume|validation|test" >&2; exit 2; fi
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT to the absolute shared experiment directory}"
: "${AUTOENCODER:?Set AUTOENCODER to the selected dit_autoencoder.pt}"
REPRESENTATION=native
exec "${PYTHON:-python}" -m graph_dit.mesh_experiment "$1" --root "$EXPERIMENT_ROOT" \
    --raw "${RAW_DATA_DIR:-${RAW_ROOT:-$EXPERIMENT_ROOT/raw}/ellipse}" --autoencoder "$AUTOENCODER" \
    --representation "$REPRESENTATION" --model "${MODEL:-diffusion}" --rope "${ROPE:-off}" --ensemble "${ENSEMBLE:-1}"
