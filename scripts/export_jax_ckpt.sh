#!/bin/bash
# Convert a MaskCO-Fast PyTorch checkpoint (step*.pt) to upstream MaskCO JAX/Flax .ckpt format.
# Usage: bash scripts/export_jax_ckpt.sh <input.pt> <output.ckpt> <step> [upstream_maskco_dir]
set -euo pipefail

PT_CKPT=$1
JAX_CKPT=$2
STEP=$3
UPSTREAM_DIR=${4:-/mnt/weka/raffi/TSP/external/MaskCO_upstream}
PT_PY=${PT_PY:-/home/hrant/miniforge3/envs/mace-polar/bin/python}
JAX_PY=${JAX_PY:-/home/hrant/miniforge3/envs/maskco_jax/bin/python}

TMP_NPZ="${PT_CKPT%.pt}_tmp_weights.npz"

"${PT_PY}" -c "
import numpy as np, torch
ck = torch.load('${PT_CKPT}', map_location='cpu', weights_only=False)
np.savez('${TMP_NPZ}', **{k: v.float().numpy() for k, v in ck['model'].items()})
"

JAX_PLATFORMS=cpu "${JAX_PY}" -m maskco_fast.ckpt_convert \
    --mode npz2jax \
    --src "${TMP_NPZ}" \
    --dst "${JAX_CKPT}" \
    --step "${STEP}" \
    --upstream_dir "${UPSTREAM_DIR}"

rm -f "${TMP_NPZ}"
echo "Exported native MaskCO JAX checkpoint: ${JAX_CKPT}"
