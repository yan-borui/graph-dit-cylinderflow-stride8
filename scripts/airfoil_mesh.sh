#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# != 2 )); then
    echo "Usage: bash scripts/airfoil_mesh.sh fixed|remesh data|prepare|train|resume|validation|test" >&2
    exit 2
fi
export AIRFOIL_MESH=$1
action=$2
case "$AIRFOIL_MESH" in fixed|remesh) ;; *) echo "Unknown mesh $1" >&2; exit 2;; esac
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT to the absolute shared experiment directory}"
export RAW_DATA_DIR=${RAW_DATA_DIR:-${RAW_ROOT:-$EXPERIMENT_ROOT/raw}/airfoil}
variant="$EXPERIMENT_ROOT/airfoil/$AIRFOIL_MESH"
export DATA_DIR="$variant/data"
method=diffusion
export RESULT_ROOT="$variant/runs/$method"
py=${PYTHON:-python}
if [[ "$action" == data ]]; then
    exec bash scripts/airfoil_4gpu.sh data
fi
export AUTOENCODER=${AUTOENCODER:-$variant/runs/vgae/campaign/runs/w512_d4-4-2_c4_seed0/dit_autoencoder.pt}
exec "$py" -m graph_dit.mesh_experiment "$action" --root "$EXPERIMENT_ROOT" --raw "$RAW_DATA_DIR" \
    --autoencoder "$AUTOENCODER" --model "${MODEL:-diffusion}" --ensemble "${ENSEMBLE:-1}"
