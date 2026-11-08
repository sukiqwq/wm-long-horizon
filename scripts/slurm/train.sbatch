#!/bin/bash
# SLURM template for the A6000 server (adjust partition/account/time; delete if the server has no SLURM).
#   sbatch scripts/slurm/train.sbatch env=pusht objective=t0_onestep training.seed=0
#SBATCH --job-name=rswm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
eval "$(micromamba shell hook -s bash 2>/dev/null || conda shell.bash hook)"
micromamba activate rswm 2>/dev/null || conda activate rswm
set -a; [ -f .env ] && source .env; set +a
python -m rswm.train "$@"
