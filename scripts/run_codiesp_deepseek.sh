#!/bin/bash
# PLANT on CodiEsp with DeepSeek-V3 (deepseek-ai/DeepSeek-V3, 671B parameters, 37B active; the
# checkpoint of the paper) on one node with 8 GPUs of 80 GB (tested: 8x A100 80GB SXM4, 1.8 TB RAM).
# The five stages are run_codiesp.sh's, with the model in 4-bit NF4 spread over all 8 GPUs.
#
# Once per box, about 30 minutes, ~2.1 TB of disk (FP8 688 GB + BF16 1.34 TB):
#   pip install hf_transfer
#   HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "from huggingface_hub import snapshot_download; \
#       snapshot_download('deepseek-ai/DeepSeek-V3', local_dir='$HOME/models/DeepSeek-V3-fp8', max_workers=16)"
#   python3 verify_sha.py deepseek-ai/DeepSeek-V3 ~/models/DeepSeek-V3-fp8      # every shard's SHA-256
#   python3 fp8_to_bf16.py ~/models/DeepSeek-V3-fp8 ~/models/deepseek-ai/DeepSeek-V3-bf16 --workers 24
#   python3 patch_deepseek_v3.py ~/models/deepseek-ai/DeepSeek-V3-bf16           # make it trainable
#   ln -sfn ~/models/deepseek-ai deepseek-ai                                     # here, in scripts/
# (fp8_to_bf16.py: the A100 has no FP8 hardware, so the block-wise FP8 weights are dequantized on the CPU.
#  patch_deepseek_v3.py: the released modelling code cannot train; see its docstring.)
#
# Settings (all of run_codiesp.sh's overrides apply, e.g. EP_CLS, EP_L2R, PLANT_SEED, STAGES, TAG):
#   MODEL=deepseek-ai/DeepSeek-V3-bf16   the converted, patched checkpoint (a local directory)
#   PLANT_GPU=0,...,7                    one process sees all GPUs; device_map="sequential"
#   PLANT_MAX_MEMORY_GIB=50              weights per GPU (plant_devices.py); leaves ~28 GB for activations
#   PLANT_SAVE_TOTAL_LIMIT=1             a checkpoint of the 4-bit model is ~340 GB; keeps best + last
# Measured on 8x A100 80GB (scripts' smoke test, 2026-11-26): load 9 min; one training step of 8 x 512
# tokens 46-49 s at 52 GB peak per GPU (2 x 512: 28-35 s); an evaluation batch of 8 x 512 12.5 s.
# At run_codiesp.sh's epochs (1 / 20 / 6 / 20) that is roughly 80 hours for one seed; fewer epochs
# (EP_CLS, EP_L2R) scale it down. Toy test of the plumbing first: create_tiny_deepseek.py, then
# MODEL=deepseek-ai/DeepSeek-V3-tiny PLANT_MAX_MEMORY_GIB=0.075 EP_CLS=1 EP_L2R=1 BASE=../tmp_codiesp_dstiny \
#   TAG=_tiny ./run_codiesp_deepseek.sh
cd "$(dirname "$0")" || exit 1
export MODEL=${MODEL:-deepseek-ai/DeepSeek-V3-bf16}
export PLANT_GPU=${PLANT_GPU:-0,1,2,3,4,5,6,7}
export PLANT_MAX_MEMORY_GIB=${PLANT_MAX_MEMORY_GIB:-50}
export PLANT_SAVE_TOTAL_LIMIT=${PLANT_SAVE_TOTAL_LIMIT:-1}
export BASE=${BASE:-../tmp_codiesp_deepseek}
[ -d "$MODEL" ] || { echo "no $MODEL here in scripts/: run the one-time steps in this script's header"; exit 1; }
grep -q "PATCHED FOR TRAINING" "$MODEL/modeling_deepseek.py" || { echo "$MODEL is not patched: python3 patch_deepseek_v3.py $MODEL"; exit 1; }
exec ./run_codiesp.sh
