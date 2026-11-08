#!/bin/bash
# SLURM template for a GPU server (adjust partition/account/time).
#   sbatch scripts/slurm/train.sbatch env=pusht objective=t0_onestep training.seed=0
# Without SLURM (the A6000 node wnlab-asimov2 has none) the same file is a plain launcher; pin a GPU yourself:
#   CUDA_VISIBLE_DEVICES=4 nohup bash scripts/slurm/train.sbatch env=pusht ... > outputs/server_logs/<name>.log 2>&1 &
#SBATCH --job-name=rswm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
if [ -x .venv/bin/python ]; then                     # uv backend (scripts/setup_env.sh)
  source .venv/bin/activate
else                                                 # conda backend
  export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
  eval "$(micromamba shell hook -s bash 2>/dev/null || conda shell.bash hook)"
  micromamba activate rswm 2>/dev/null || conda activate rswm
fi
set -a; [ -f .env ] && source .env; set +a
python -m rswm.train "$@"
