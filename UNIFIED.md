# airfoil with the unified VGAE

Use branch `feature/airfoil-unified-vgae-4gpu` in the VGAE and DiT repositories.
Run from the DiT repository root in the existing four-GPU environment.
This launcher forces remeshed Airfoil and scores predictions on original points.
The validation selection metric uses the original mesh. The monitor keeps
the remeshed UV error and ground-truth round-trip error separately.
Other training diagnostics and saved predictions stay on the model mesh.
Use the frozen UVP export and a fresh absolute experiment directory per export.
Keep these paths identical across both arms.

```bash
export AUTOENCODER=/data/vgae/airfoil/export/dit_autoencoder.pt
export EXPERIMENT_ROOT=/data/dit/airfoil-unified
# Optional shared download location (default $EXPERIMENT_ROOT/raw)
# export RAW_DATA_DIR=/data/raw/airfoil
bash scripts/unified_4gpu.sh diffusion train
bash scripts/unified_4gpu.sh deterministic train
```

Each train command prepares data and a shared latent cache under a lock,
then trains a separate 1+64 model (four ranks, global batch 4, seed 0).
Use prepare for cache creation alone and resume for interrupted training.
Every 12,500 updates the monitor ranks raw and both EMA weights on all 100
validation trajectories. The matched comparison fixes update 250,000 and
EMA 0.999 for both arms. Training automatically proceeds to Test100 at that
endpoint. Use test to retry evaluation without retraining, or validation
for the matching endpoint report. Diffusion defaults to three S6/K1 draws.
For S6/K8 use `bash scripts/unified_4gpu.sh diffusion test 8`.
Deterministic inference runs once.

Find runs and reports in `$EXPERIMENT_ROOT/airfoil/remesh/unified/`.
Use this launcher for unified exports. Other commands in the repository
describe historical experiments.

After both Test100 reports exist, pair S6/K1 and deterministic results.
Positive delta in percentage points favors diffusion.

```bash
python -m graph_dit.mesh_compare unified --dataset airfoil --split test \
    --root "$EXPERIMENT_ROOT" --output "$EXPERIMENT_ROOT/airfoil/paired-test"
```
