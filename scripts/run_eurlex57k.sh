#!/bin/bash
# PLANT Stages 2-5 on a fixed subset of EURLEX57K (public, CC BY-ND 4.0; scripts/create_eurlex57k.py) with
# Qwen3-8B, in skip-push, local-chaining mode (nothing is uploaded). Logs: ~/eurlex_logs<TAG>/<stage>.log.
# Differences from scripts/run_codiesp.sh, for RQ6 on a second dataset:
#   - no Stage 1: Stages 2 and 4 both start from the base LLM with a fresh LoRA (Stage 4 always did; the
#     CodiEsp baseline started from the Stage 1 adapter);
#   - MIG=train: the neighbour MIG relies on ICD-10 code prefixes, which EUROVOC concept ids do not have;
#   - every document is one 512-token chunk (create_eurlex57k.py cuts the text to 510 Qwen3 tokens), so
#     Stage 3 reads 512 tokens, and the epochs are fewer (10,000 training documents instead of 500).
# Usage: scripts/run_eurlex57k.sh   (after scripts/create_eurlex57k.py has built the CSV)
# Overrides: MODEL=<base model, default Qwen/Qwen3-8B>; a gated model needs a Hugging Face token
#            EP_CLS=<epochs, stages 2/5> EP_L2R=<epochs, stage 4> LR_CLS=<learning rate, stages 2/5>
#            SEL=<selection metric, stages 2/5>
#            MIG=train (the only option here)
#            PLANT_SEED=<seed, default 42>  PLANT_GPU=<GPU index, default 0>
#            BASE=<output base dir, default ../tmp_eurlex>; use one per parallel run
#            STAGES="2 5" (rerun some stages, reusing the others' outputs)
#            TAG=_x (suffix for the log dir and the output dirs of the stages being run)
cd "$(dirname "$0")" || exit 1                  # run from scripts/, wherever the repo lives
export PATH="$HOME/.local/bin:$PATH"            # accelerate lives in ~/.local/bin
export TOKENIZERS_PARALLELISM=False
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=${MODEL:-Qwen/Qwen3-8B}
[[ $MODEL == Qwen/Qwen3-8B ]] && unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # public: no token needed

DATASET_BASE=${DATASET_BASE:-eurlex57k}          # eurlex57k_smoke: the small smoke-test subset
BASE=${BASE:-../tmp_eurlex}
MIG=${MIG:-train}
[[ $MIG == train ]] || { echo "MIG=$MIG: only MIG=train applies to EURLEX57K"; exit 1; }
DESC_ARGS2=(); DESC_ARGS5=()   # no training-time description head here (its keys are CodiEsp-only); PLANT-D: posthoc_eurlex.py
CSV=${CSV:-$HOME/.xcube/data/${DATASET_BASE}/${DATASET_BASE}_full.csv}
export PLANT_SEED=${PLANT_SEED:-42} PLANT_GPU=${PLANT_GPU:-0}
SOURCE_URL=${SOURCE_URL:-XURLs.EURLEX57K}        # XURLs.EURLEX57K_SMOKE with DATASET_BASE=eurlex57k_smoke
RARE_THRESHOLD=8          # few/head boundary: train freq < 8 = rare (incl. zero), >= 8 = head
EP_CLS=${EP_CLS:-3}       # epochs for the classifiers (stages 2/5); the best epoch on dev is kept
EP_L2R=${EP_L2R:-2}       # epochs for L2R pretraining (stage 4); the best epoch on dev is kept
LR_CLS=${LR_CLS:-3e-5}    # peak learning rate for the classifiers (stages 2/5); CodiEsp's value (chosen on CodiEsp dev), not tuned here
STAGES=${STAGES:-"2 3 4 5"}    # no Stage 1 (see the header)
TAG=${TAG:-}
SEL=${SEL:-r_precision}   # checkpoint selection for stages 2/5 (stage 4: ndcg@25); R-precision adapts to each note
LOGDIR="$HOME/eurlex_logs$TAG"; mkdir -p "$LOGDIR"

source setup_plant_names.sh "${DATASET_BASE}_full" "$MODEL" "$BASE" > "$LOGDIR/names.log"
echo "=== config $(date -u +%FT%TZ) MODEL=$MODEL MIG=$MIG PLANT_SEED=$PLANT_SEED PLANT_GPU=$PLANT_GPU BASE=$BASE commit=$(git log --oneline -1 2>/dev/null | cut -c1-60)" | tee -a "$LOGDIR/timeline.txt"
for s in 2 3 4 5; do   # tag only the output dirs of the stages this call runs
    [[ " $STAGES " == *" $s "* ]] && eval "STAGE${s}_OUTPUT_DIR=\${STAGE${s}_OUTPUT_DIR}\$TAG"
done
STAGE1_LOCAL="$BASE_DIR/${SOURCE_URL#XURLs.}/$STAGE1_OUTPUT_DIR"
STAGE4_LOCAL="$BASE_DIR/${SOURCE_URL#XURLs.}/$STAGE4_OUTPUT_DIR"

nvidia-smi -i "$PLANT_GPU" --query-gpu=timestamp,memory.used --format=csv,noheader -l 15 > "$LOGDIR/gpu_mem.csv" &
GPU_LOGGER=$!
trap 'kill $GPU_LOGGER 2>/dev/null' EXIT

run() {   # a stage fails on a non-zero exit status or on an error in its log
    local name=$1; shift
    [[ " $STAGES " == *" ${name#stage} "* ]] || { echo "=== $name skipped (STAGES=$STAGES)" | tee -a "$LOGDIR/timeline.txt"; return; }
    echo "=== $name start $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"
    "$@" > "$LOGDIR/$name.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ] || grep -q -E "CUDA out of memory|An error occurred|Traceback \(most recent call last\)" "$LOGDIR/$name.log"; then
        echo "=== $name FAILED $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"; exit 1
    fi
    echo "=== $name done $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"
}

# --- Stage 1: LLM domain adaptation (LoRA, causal LM) ----------------------
run stage1 launches/launchLLM \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" --max_length=512 \
    --base_dir="$BASE_DIR" --output_dir="$STAGE1_OUTPUT_DIR" \
    --hub_model_id="$STAGE1_HUB_ID" --model_name="$BASE_MODEL_NAME" \
    --do_fresh_training --num_train_epochs=1 \
    --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
    --gradient_accumulation_steps=1 --skip_push_to_hub

# --- Stage 2: baseline classifier (also writes labels_partition.json) -------
run stage2 launches/launchmultilabelclas \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" --max_length=512 \
    --base_dir="$BASE_DIR" --output_dir="$STAGE2_OUTPUT_DIR" \
    --hub_model_id="$BASE_MODEL_NAME" --model_name="$BASE_MODEL_NAME" \
    --task="multilabel-classify" --do_fresh_training \
    --num_train_epochs=$EP_CLS --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
    --learning_rate=$LR_CLS --final_lr_scheduling=1e-6 --warmup_steps=5 \
    --metric_for_best_model="$SEL" --rare_threshold="$RARE_THRESHOLD" \
    --label_coverage_frac=1.0 --skip_push_to_hub "${DESC_ARGS2[@]}"

# --- Stage 3: MIG bootstrap (needs Stage 2's labels_partition.json) ---------
# CodiEsp's longest case is ~1.4K tokens, so 2048 covers every case in full.
# MIG=neighbours (default): Stage 3 runs twice. The first pass computes MIG on the training notes.
# build_mig_override.py then gives codes without training notes the MIG of their ICD-prefix
# neighbours' training notes and smooths rare codes toward their neighbours (training notes and
# code identities only), and the second pass ranks tokens with that table. MIG=train skips this.
STAGE3_MIG_DIR=$STAGE3_OUTPUT_DIR
[[ $MIG == neighbours ]] && STAGE3_MIG_DIR=${STAGE3_OUTPUT_DIR}_nb
stage3() {
    launches/launch_l2rboot \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" \
    --base_dir="$BASE_DIR" --output_dir="$1" \
    --hub_model_id="$STAGE3_HUB_ID" --bs=8 --chnk_sz=200 --max_length=512
}
stage3_all() {
    stage3 "$STAGE3_OUTPUT_DIR" || return 1
    [[ $MIG == neighbours ]] || return 0
    local d="$BASE_DIR/${SOURCE_URL#XURLs.}" tables="$BASE_DIR/${SOURCE_URL#XURLs.}/mig_neighbours"
    python3 build_mig_override.py --info "$d/$STAGE3_OUTPUT_DIR/${DATASET_SHORT}_tok_lbl_info.pkl" --tokenizer "$MODEL" \
        --csv "$CSV" --partition "$d/labels_partition.json" --outdir "$tables" || { echo "An error occurred: build_mig_override.py"; return 1; }
    PLANT_MIG_OVERRIDE="$tables/union_p2+smooth1.pt" stage3 "$STAGE3_MIG_DIR"
}
run stage3 stage3_all

# --- Stage 4: L2R attention pretraining (batch 2 x accum 4 = effective 8) ---
run stage4 launches/launch_l2r_training \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" \
    --data_l2r_fname_prefix="$DATASET_SHORT" --max_length=512 \
    --base_dir="$BASE_DIR" --l2r_boot_dir="$STAGE3_MIG_DIR" \
    --output_dir="$STAGE4_OUTPUT_DIR" \
    --hub_model_id="$BASE_MODEL_NAME" --model_name="$BASE_MODEL_NAME" \
    --do_fresh_training --num_train_epochs=$EP_L2R --learning_rate=1e-4 --warmup_steps=0 \
    --metric_for_best_model="ndcg@25" \
    --per_device_train_batch_size=2 --per_device_eval_batch_size=2 \
    --gradient_accumulation_steps=4 --skip_push_to_hub

# --- Stage 5: PLANT classifier (starts from Stage 4's local L2R output) ----
run stage5 launches/launchmultilabelclas \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" --max_length=512 \
    --base_dir="$BASE_DIR" --output_dir="$STAGE5_OUTPUT_DIR" \
    --hub_model_id="$STAGE4_LOCAL" --model_name="$BASE_MODEL_NAME" \
    --task="multilabel-plantclassify" --do_fresh_training \
    --num_train_epochs=$EP_CLS --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
    --learning_rate=$LR_CLS --final_lr_scheduling=1e-6 --warmup_steps=5 \
    --metric_for_best_model="$SEL" --rare_threshold="$RARE_THRESHOLD" \
    --label_coverage_frac=1.0 --skip_push_to_hub "${DESC_ARGS5[@]}"

echo "=== ALL STAGES DONE $(date -u +%FT%TZ) (EP_CLS=$EP_CLS EP_L2R=$EP_L2R LR_CLS=$LR_CLS SEL=$SEL MIG=$MIG PLANT_SEED=$PLANT_SEED STAGES=\"$STAGES\" TAG=$TAG)" | tee -a "$LOGDIR/timeline.txt"
