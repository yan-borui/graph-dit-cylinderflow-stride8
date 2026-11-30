#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# != 1 )); then echo "Usage: bash scripts/dynamics_mesh.sh prepare|train|resume|validation|test" >&2; exit 2; fi
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT to the absolute shared experiment directory}"
: "${AUTOENCODER:?Set AUTOENCODER to the selected dit_autoencoder.pt}"
: "${REPRESENTATION:?Choose original (1180) or plain (1740)}"
reuse=()
if [[ -n "${REUSE_RUN:-}" || -n "${REUSE_ARTIFACTS:-}" ]]; then
    reuse=(--reuse-run "${REUSE_RUN:?Set both historical paths}" --reuse-artifacts "${REUSE_ARTIFACTS:?Set both historical paths}")
fi
exec "${PYTHON:-python}" -m graph_dit.mesh_experiment "$1" --root "$EXPERIMENT_ROOT" \
    --raw "${RAW_DATA_DIR:-${RAW_ROOT:-$EXPERIMENT_ROOT/raw}}" --autoencoder "$AUTOENCODER" \
    --representation "$REPRESENTATION" --model "${MODEL:-diffusion}" --rope "${ROPE:-off}" --ensemble "${ENSEMBLE:-1}" "${reuse[@]}"
