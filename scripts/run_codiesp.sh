#!/bin/bash
# All five PLANT stages on CodiEsp (public, CC BY 4.0) with Mistral-7B-Instruct-v0.3,
# in skip-push, local-chaining mode (nothing is uploaded). This is the script behind
# the walkthrough results in README.md. Logs: ~/codiesp_logs/<stage>.log.
# Usage: scripts/run_codiesp.sh   (after scripts/create_codiesp.py has built the CSV)
# Overrides: MODEL=<base model, default mistralai/Mistral-7B-Instruct-v0.3>; a gated model such as
#              meta-llama/Llama-3.1-8B-Instruct needs a Hugging Face token (HF_TOKEN or huggingface-cli login)
#            EP_CLS=<epochs, stages 2/5> EP_L2R=<epochs, stage 4> LR_CLS=<learning rate, stages 2/5>
#            SEL=<selection metric, stages 2/5>
#            MIG=neighbours (default) | train | prior   which MIG table Stage 4 learns from (see README)
#            PRIOR_M=<prior strength in notes, default 16>  PRIOR_RARE_BELOW=<apply the prior only to codes
#              with fewer training notes, keeping the neighbour table for the rest; default 0 = all codes>
#            PLANT_SEED=<seed, default 42>  PLANT_GPU=<GPU index, default 0>
#            DESC=exact|ctx  adds the PLANT-D description head (multilabel_classify.py, DescriptionEvidence) to the
#              classifiers of Stages 2 and 5; DESC_GAMMA_2=<default 0.5> and DESC_GAMMA_5=<default 1> weigh the
#              description evidence, DESC_KAPPA=<default 1> sets lam = n / (n + kappa), DESC_DROPOUT=1 applies
#              lam as dropout in training, DESC_POWER=<default 4> sharpens the ctx match. Unset (default): the
#              classifiers as before.
#            BASE=<output base dir, default ../tmp_codiesp>; use one per parallel run
#            STAGES="2 5" (rerun some stages, reusing the others' outputs)
#            TAG=_x (suffix for the log dir and the output dirs of the stages being run)
cd "$(dirname "$0")" || exit 1                  # run from scripts/, wherever the repo lives
export PATH="$HOME/.local/bin:$PATH"            # accelerate lives in ~/.local/bin
export TOKENIZERS_PARALLELISM=False
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=${MODEL:-mistralai/Mistral-7B-Instruct-v0.3}
[[ $MODEL == mistralai/Mistral-7B-Instruct-v0.3 ]] && unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # public: no token needed

DATASET_BASE="codiesp_icd10"
BASE=${BASE:-../tmp_codiesp}
MIG=${MIG:-neighbours}
[[ $MIG =~ ^(neighbours|train|prior)$ ]] || { echo "unknown MIG=$MIG (neighbours, train or prior)"; exit 1; }
PRIOR_M=${PRIOR_M:-16}
PRIOR_RARE_BELOW=${PRIOR_RARE_BELOW:-0}
DESC=${DESC:-}
[[ -z $DESC || $DESC == exact || $DESC == ctx ]] || { echo "unknown DESC=$DESC (exact, ctx, or unset)"; exit 1; }
DESC_ARGS2=(); DESC_ARGS5=()
if [[ -n $DESC ]]; then
    DESC_COMMON=(--desc_kernel="$DESC" --desc_kappa="${DESC_KAPPA:-1}" --desc_head_dropout="${DESC_DROPOUT:-0}" --desc_power="${DESC_POWER:-4}")
    DESC_ARGS2=("${DESC_COMMON[@]}" --desc_gamma="${DESC_GAMMA_2:-0.5}")
    DESC_ARGS5=("${DESC_COMMON[@]}" --desc_gamma="${DESC_GAMMA_5:-1}")
fi
CSV=${CSV:-$HOME/.xcube/data/codiesp/${DATASET_BASE}_full.csv}
export PLANT_SEED=${PLANT_SEED:-42} PLANT_GPU=${PLANT_GPU:-0}
SOURCE_URL="XURLs.CODIESP"
RARE_THRESHOLD=8          # few/head boundary: train freq < 8 = rare (incl. zero), >= 8 = head
EP_CLS=${EP_CLS:-20}      # epochs for the classifiers (stages 2/5); the best epoch on dev is kept
EP_L2R=${EP_L2R:-6}       # epochs for L2R pretraining (stage 4); the best epoch on dev is kept
LR_CLS=${LR_CLS:-3e-5}    # peak learning rate for the classifiers (stages 2/5); chosen on dev from {1e-4, 3e-5}
STAGES=${STAGES:-"1 2 3 4 5"}
TAG=${TAG:-}
SEL=${SEL:-r_precision}   # checkpoint selection for stages 2/5 (stage 4: ndcg@25); R-precision adapts to each note
LOGDIR="$HOME/codiesp_logs$TAG"; mkdir -p "$LOGDIR"

source setup_plant_names.sh "${DATASET_BASE}_full" "$MODEL" "$BASE" > "$LOGDIR/names.log"
echo "=== config $(date -u +%FT%TZ) MODEL=$MODEL MIG=$MIG$([[ $MIG == prior ]] && echo " PRIOR_M=$PRIOR_M PRIOR_RARE_BELOW=$PRIOR_RARE_BELOW")$([[ -n $DESC ]] && echo " DESC=$DESC stage2:${DESC_ARGS2[*]} stage5:${DESC_ARGS5[*]}") PLANT_SEED=$PLANT_SEED PLANT_GPU=$PLANT_GPU BASE=$BASE commit=$(git log --oneline -1 2>/dev/null | cut -c1-60)" | tee -a "$LOGDIR/timeline.txt"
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
    --hub_model_id="$STAGE1_LOCAL" --model_name="$BASE_MODEL_NAME" \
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
# MIG=prior: build_mig_prior.py shrinks every code's MIG toward a prior in which the tokens of the
# code's official English description are likely (training notes and the CodiEsp code table only),
# so that codes with few or no training notes rank description words, not one note's rare tokens,
# first. With PRIOR_RARE_BELOW=R it replaces only codes with fewer than R training notes.
STAGE3_MIG_DIR=$STAGE3_OUTPUT_DIR
[[ $MIG == neighbours ]] && STAGE3_MIG_DIR=${STAGE3_OUTPUT_DIR}_nb
[[ $MIG == prior ]] && STAGE3_MIG_DIR=${STAGE3_OUTPUT_DIR}_pr
stage3() {
    launches/launch_l2rboot \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" \
    --base_dir="$BASE_DIR" --output_dir="$1" \
    --hub_model_id="$STAGE3_HUB_ID" --bs=8 --chnk_sz=200 --max_length=2048
}
stage3_all() {
    stage3 "$STAGE3_OUTPUT_DIR" || return 1
    [[ $MIG == train ]] && return 0
    local d="$BASE_DIR/${SOURCE_URL#XURLs.}" tables="$BASE_DIR/${SOURCE_URL#XURLs.}/mig_neighbours"
    local info="$d/$STAGE3_OUTPUT_DIR/${DATASET_SHORT}_tok_lbl_info.pkl" table
    if [[ $MIG == neighbours || $PRIOR_RARE_BELOW -gt 0 ]]; then
        python3 build_mig_override.py --info "$info" --tokenizer "$MODEL" \
            --csv "$CSV" --partition "$d/labels_partition.json" --outdir "$tables" || { echo "An error occurred: build_mig_override.py"; return 1; }
    fi
    table="$tables/union_p2+smooth1.pt"
    if [[ $MIG == prior ]]; then
        local keep=()
        [[ $PRIOR_RARE_BELOW -gt 0 ]] && keep=(--keep_from "$table" --rare_below "$PRIOR_RARE_BELOW")
        python3 build_mig_prior.py --info "$info" --csv "$CSV" --partition "$d/labels_partition.json" \
            --outdir "$d/mig_prior$TAG" --strength "$PRIOR_M" --name table "${keep[@]}" || { echo "An error occurred: build_mig_prior.py"; return 1; }
        table="$d/mig_prior$TAG/table.pt"
    fi
    PLANT_MIG_OVERRIDE="$table" stage3 "$STAGE3_MIG_DIR"
}
run stage3 stage3_all

# --- Stage 4: L2R attention pretraining (batch 2 x accum 4 = effective 8) ---
run stage4 launches/launch_l2r_training \
    --source_url="$SOURCE_URL" --data="$DATASET_NAME" \
    --data_l2r_fname_prefix="$DATASET_SHORT" --max_length=512 \
    --base_dir="$BASE_DIR" --l2r_boot_dir="$STAGE3_MIG_DIR" \
    --output_dir="$STAGE4_OUTPUT_DIR" \
    --hub_model_id="$STAGE1_LOCAL" --model_name="$BASE_MODEL_NAME" \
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

echo "=== ALL STAGES DONE $(date -u +%FT%TZ) (EP_CLS=$EP_CLS EP_L2R=$EP_L2R LR_CLS=$LR_CLS SEL=$SEL MIG=$MIG$([[ $MIG == prior ]] && echo " PRIOR_M=$PRIOR_M PRIOR_RARE_BELOW=$PRIOR_RARE_BELOW")$([[ -n $DESC ]] && echo " DESC=$DESC") PLANT_SEED=$PLANT_SEED STAGES=\"$STAGES\" TAG=$TAG)" | tee -a "$LOGDIR/timeline.txt"
