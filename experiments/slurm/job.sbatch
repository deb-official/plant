#!/bin/bash
# A generic Slurm job around any runner of this repository, e.g. experiments/redesign/run_arm.sh.
# Replace the placeholders in <...> below (or delete those lines and pass the options on the sbatch line), then submit
# from the repository root:
#
#   sbatch --export=ALL,DATASET=eurlex57k,SEED=1,ARM=w1d experiments/slurm/job.sbatch experiments/redesign/run_arm.sh
#
# The first argument is the runner, relative to the directory you submit from; any further arguments are passed to it.
# The runner reads its inputs from the environment. A value with a comma (PH=nospec,temp=4.5) cannot go through
# --export=VAR=...: export it in your shell before sbatch and keep --export=ALL. See experiments/slurm/README.md.
#SBATCH --job-name=plant
#SBATCH --account=<your account>
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:<gpu type>:1
#SBATCH --time=<HH:MM:SS>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=112G
#SBATCH --output=slurm-%x.%j.out
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "usage: sbatch [options] experiments/slurm/job.sbatch <runner> [runner arguments]" >&2
  exit 2
fi
RUNNER=$1
shift
cd "${SLURM_SUBMIT_DIR:-.}"                 # Slurm runs a copy of this file; paths are relative to the submit directory
if [ ! -f "$RUNNER" ]; then
  echo "no runner at $RUNNER (relative to $PWD)" >&2
  exit 2
fi
echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] job ${SLURM_JOB_ID:-?} on $(hostname): bash $RUNNER $*"
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true; fi
# Slurm makes the allocated GPU visible as index 0, so the runner's default GPU=0 is the right one.
exec bash "$RUNNER" "$@"
