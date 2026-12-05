#!/bin/bash
# The full CodiEsp pipeline once per seed, in parallel, one GPU per seed (e.g. on a 4-GPU box).
# Usage: scripts/run_codiesp_seeds.sh [seed ...]        (default seeds: 1 2 3 4)
# The n-th seed runs on GPU GPU0+n-1 (GPU0 defaults to 0), into BASE=<BASE_PREFIX>_s<seed> (BASE_PREFIX
# defaults to ../tmp_codiesp) with logs in ~/codiesp_logs_s<seed>/ (outputs of different seeds never
# share a directory). Every other setting is run_codiesp.sh's default (Mistral-7B, the neighbour
# MIG, lr 3e-5, ...) and can be overridden the same way, e.g. MIG=train scripts/run_codiesp_seeds.sh 1 2,
# or MODEL=meta-llama/Llama-3.1-8B-Instruct BASE_PREFIX=../tmp_codiesp_llama scripts/run_codiesp_seeds.sh 1 2.
# When all runs print ALL STAGES DONE:
#   python3 scripts/eval_codiesp.py tmp_codiesp_s1 tmp_codiesp_s2 tmp_codiesp_s3 tmp_codiesp_s4
# Accelerate must be configured for one process per run (CUDA_VISIBLE_DEVICES=0 accelerate config
# default --mixed_precision bf16); PLANT_GPU then picks each run's GPU.
cd "$(dirname "$0")" || exit 1
seeds=("$@"); [ ${#seeds[@]} -eq 0 ] && seeds=(1 2 3 4)
prefix=${BASE_PREFIX:-../tmp_codiesp}
gpu=${GPU0:-0}
for seed in "${seeds[@]}"; do
    env PLANT_SEED="$seed" PLANT_GPU="$gpu" BASE="${prefix}_s$seed" TAG="_s$seed" \
        setsid nohup bash run_codiesp.sh > "$HOME/codiesp_run_s$seed.out" 2>&1 < /dev/null &
    echo "seed $seed on GPU $gpu: logs ~/codiesp_logs_s$seed/, outputs ${prefix}_s$seed/"
    gpu=$((gpu + 1))
done
