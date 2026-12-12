#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${AUTOENCODER:?Set AUTOENCODER to the matching export/dit_autoencoder.pt}"
: "${EXPERIMENT_ROOT:?Use a fresh absolute directory for each export}"
export AIRFOIL_MESH=remesh
model=${1:?Specify diffusion or deterministic}
action=${2:?Specify prepare, train, resume, validation or test}
if (( $# > 3 )); then
    echo 'Expected MODEL ACTION [ENSEMBLE]' >&2
    exit 2
fi
exec python -m graph_dit.mesh_experiment "$action" --model "$model" \
    --root "$EXPERIMENT_ROOT" --autoencoder "$AUTOENCODER" \
    --raw "${RAW_DATA_DIR:-$EXPERIMENT_ROOT/raw}" --representation unified \
    --ensemble "${3:-1}"
