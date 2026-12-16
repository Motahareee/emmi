#!/bin/bash
#SBATCH --job-name=emma_raw_baselines
#SBATCH --output=logs/raw_baselines_%j.out
#SBATCH --error=logs/raw_baselines_%j.err
#SBATCH --gres=gpu:rtx:1
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --partition=gpu
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cststm@gmail.com

# Raw-data offload baselines (paper revision):
#   A — same EMMI model run server-side: payload + encoding latency
#   B — native LLaVA-1.5-7B on raw image + caption: zero-shot, linear probe, latency
#
# RTX 6000 partition to match the paper's server-side latency numbers.
#
# BEFORE submitting, on a login node (needs internet), from the repo dir:
#   source /scratch/user/motahare/emma_env/bin/activate
#   export HF_HOME=/scratch/user/motahare/hf_cache
#   python3 eval_raw_offload.py --fetch-only
#   python3 eval_llava_raw.py   --fetch-only

set -e
mkdir -p logs results

module load GCCcore/13.2.0 Python/3.11.5 CUDA/12.1.1
source /scratch/user/motahare/emma_env/bin/activate

export HF_HOME=/scratch/user/motahare/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

cd "$SLURM_SUBMIT_DIR"

echo "Node:  $SLURMD_NODENAME"
echo "GPU:   $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start: $(date)"

python3 eval_raw_offload.py --n-runs 200 --warmup 30
python3 eval_llava_raw.py

echo "Done: $(date)"
