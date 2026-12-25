#!/bin/bash
#SBATCH --job-name=maskco-c10k-4gpu
#SBATCH --partition=research
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=5-00:00:00
#SBATCH --exclude=gpu02
#SBATCH --output=results/%x-%j.out
#
# MaskCO-Fast on 4x H100 (global batch_size=64 = 4 x 16, ~0.97 s/step -> ~8.8 days total).
# Auto-resumes from newest ckpts/<NAME>/step*.pt if chained across two 5-day jobs.
set -euo pipefail

NAME=${NAME:-c10ks_nn3_1250k_40ep}
STEPS=${STEPS:-781250}
DATA=${DATA:-/mnt/weka/raffi/TSP/external/datasets/tsp10000_c3_1250k_fast_nn3.npz}
SAVEDIR=${SAVEDIR:-ckpts/${NAME}}
PYTHON_BIN=${PYTHON_BIN:-/home/hrant/miniforge3/envs/mace-polar/bin}

mkdir -p results "${SAVEDIR}"
export TRITON_DEFAULT_FP_FUSION=1
export OMP_NUM_THREADS=4

[ -f "${SAVEDIR}/step${STEPS}.pt" ] && { echo "Already finished (${SAVEDIR}/step${STEPS}.pt)"; exit 0; }
[ -f "${DATA}" ] || { echo "Missing dataset: ${DATA}" >&2; exit 1; }

"${PYTHON_BIN}/torchrun" --standalone --nproc_per_node=4 train_tsp.py \
    --data "${DATA}" \
    --savedir "${SAVEDIR}" \
    --num_nodes 10000 \
    --batch_size 64 \
    --num_steps "${STEPS}" \
    --num_warmup_steps 0 \
    --peak_lr 1e-3 \
    --end_lr 1e-6 \
    --weight_decay 1e-2 \
    --save_interval 5000 \
    --log_interval 10 \
    --num_workers 4
