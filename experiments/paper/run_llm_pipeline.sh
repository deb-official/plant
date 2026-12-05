#!/bin/bash
# The five-stage LLM pipeline, one config per experiment (configs/*_llm.env): RQ5 on the EURLex-4K and
# Wiki10-31K subsets, RQ6 on MIMIC-IV-few. It calls scripts/launches/{launchLLM, launchmultilabelclas, launch_l2rboot,
# launch_l2r_training} from scripts/ with each config's settings, in skip-push, local-chaining mode
# (nothing is uploaded), as scripts/run_codiesp.sh does. scripts/setup_plant_names.sh names every output folder.
#
# Stages: 1 LoRA domain adaptation of the base LLM; 2 the baseline classifier (the paper's "FT"); 3 MIG between tokens
# and labels; 4 learning-to-rank pretraining of the label attention (with Stage 3, the paper's Stage 1); 5 the PLANT
# classifier (the paper's Stage 2). Stage 3 needs Stage 2's labels_partition.json, Stage 5 needs Stage 4's output.
#
# Usage, from experiments/paper/:
#   CONFIG=configs/mimic4_few_llm.env ./run_llm_pipeline.sh                    # every model of the config, in turn
#   CONFIG=configs/mimic4_few_llm.env MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="2 5" ./run_llm_pipeline.sh
#   DRYRUN=1 CONFIG=configs/wiki10_31k_sample_llm.env ./run_llm_pipeline.sh    # print the commands, run nothing
#
# Environment (all optional except CONFIG):
#   CONFIG      the config: a path, or a path relative to experiments/paper/
#   MODEL       one base model (a Hugging Face id); default: each of the config's MODELS in turn
#   STAGES      default "1 2 3 4 5"
#   SET         overrides of config values, e.g. SET="CLS_EPOCHS=1 S4_EPOCHS=3" (logged with the run)
#   XCUBE_HOME  dataset root, default ~/.xcube: the CSV is $XCUBE_HOME/data/<folder>/<DATASET_BASE>_full.csv
#   OUT_BASE    --base_dir of every stage (default: the config's RECORDED_BASE_DIR), relative to scripts/
#   PLANT_GPU   GPU index (default 0)
#   PLANT_SEED  seed of Stages 1, 2, 4 and 5 (default 42)
#   LOGDIR      this runner's logs (default $OUT_BASE/runner_logs/<dataset>_<model>)
#   DRYRUN=1    print every command and the files it reads; run nothing. Works with bash 3.2; real runs need
#               bash >= 4 (the launch wrappers use associative arrays).
# Gated models (Llama-3.1-8B-Instruct) need a Hugging Face login: huggingface-cli login, or HF_TOKEN.
# Phi-3-small-8k-instruct needs flash-attn (pip install flash-attn --no-build-isolation).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
die() { echo "run_llm_pipeline.sh: $*" >&2; exit 1; }

: "${CONFIG:?set CONFIG, for example CONFIG=configs/mimic4_few_llm.env}"
if [[ -f $CONFIG ]]; then CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
elif [[ -f $HERE/$CONFIG ]]; then CONFIG="$HERE/$CONFIG"
else die "config not found: $CONFIG"; fi
# shellcheck source=/dev/null
source "$CONFIG"
SET=${SET:-}
for kv in $SET; do
    key=${kv%%=*}
    [[ $kv == *=* && -n ${!key+x} ]] || die "SET: '$kv' is not KEY=VALUE for a value of $CONFIG"
    printf -v "$key" '%s' "${kv#*=}"
done

cd "$REPO/scripts"                      # the launch wrappers run from scripts/
DRYRUN=${DRYRUN:-0}
STAGES=${STAGES:-"1 2 3 4 5"}
export XCUBE_HOME=${XCUBE_HOME:-$HOME/.xcube}
export PLANT_GPU=${PLANT_GPU:-0}
export PLANT_SEED=${PLANT_SEED:-42}
export TOKENIZERS_PARALLELISM=False
if [[ -n ${ALLOC_CONF:-} ]]; then export PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF; fi
OUT_BASE=${OUT_BASE:-$RECORDED_BASE_DIR}
ERR_RE='CUDA out of memory|An error occurred|Traceback \(most recent call last\)'
if [[ $DRYRUN != 1 ]] && (( BASH_VERSINFO[0] < 4 )); then
    die "real runs need bash >= 4 (the launch wrappers use associative arrays); DRYRUN=1 works with this bash"
fi

data_folder() {   # the folder untar_xxx(XURLs.<NAME>) returns, under $XCUBE_HOME/data (xcube/data/external.py)
    case ${1#XURLs.} in
        MIMIC4_DEMO) echo mimic4_demo ;;      MIMIC4) echo mimic4 ;;
        MIMIC3_DEMO) echo mimic3_demo ;;      MIMIC3) echo mimic3 ;;
        EURLEX_4K) echo Eurlex-4k ;;
        WIKI10_31K) echo Wiki10-31K ;;
        CODIESP) echo codiesp ;;              EURLEX57K) echo eurlex57k ;;
        *) die "no data folder known for $1" ;;
    esac
}
SRC=${SOURCE_URL#XURLs.}                 # the stages write under $OUT_BASE/$SRC/
CSV_DIR="$XCUBE_HOME/data/$(data_folder "$SOURCE_URL")"

plant_names() {   # source scripts/setup_plant_names.sh; under bash 3.2 (DRYRUN only) emulate its ${var,,} with tr
    if (( BASH_VERSINFO[0] >= 4 )); then
        # shellcheck source=/dev/null
        source setup_plant_names.sh "$@" > /dev/null
    else
        eval "$(sed -E 's/\$\{([A-Za-z_][A-Za-z0-9_]*),,\}/$(printf %s "${\1}" | tr "[:upper:]" "[:lower:]")/g' \
            setup_plant_names.sh)" > /dev/null
    fi
}

quote_arg() {     # one argument as a shell word: bare when safe, else quoted after its --key=
    local a=$1 safe='^[A-Za-z0-9_./:=@%+,-]*$' k="" v=$1
    if [[ $a =~ $safe ]]; then printf '%s' "$a"; return; fi
    if [[ $a == --*=* ]]; then k="${a%%=*}="; v=${a#*=}; fi
    if [[ $v != *"'"* ]]; then printf "%s'%s'" "$k" "$v"
    elif [[ $v != *[\"\$\`\\]* ]]; then printf '%s"%s"' "$k" "$v"
    else printf '%q' "$a"; fi
}
show_cmd() {      # the wrapper on one line, then one argument per line
    local a out
    out=$(quote_arg "$1")
    shift
    for a in "$@"; do out+=$' \\\n    '"$(quote_arg "$a")"; done
    printf '%s\n' "$out"
}

NEEDS=()
run_stage() {     # $1 = stage number, $2 = title, the rest = the command; NEEDS = files it reads
    local s=$1 title=$2 p
    local -a missing=()
    shift 2
    if [[ " $STAGES " != *" $s "* ]]; then
        if [[ $DRYRUN == 1 ]]; then echo "# stage $s skipped (STAGES=\"$STAGES\"): $title"; echo; fi
        return 0
    fi
    if [[ $DRYRUN == 1 ]]; then
        echo "# stage $s: $title"
        for p in ${NEEDS[@]+"${NEEDS[@]}"}; do echo "#   needs $p"; done
        show_cmd "$@"; echo
        return 0
    fi
    for p in ${NEEDS[@]+"${NEEDS[@]}"}; do if [[ ! -e $p ]]; then missing+=("$p"); fi; done
    if (( ${#missing[@]} )); then printf '  missing: %s\n' "${missing[@]}" >&2; die "inputs missing for stage $s"; fi
    mkdir -p "$LOG"
    echo "=== stage$s start $(date -u +%FT%TZ)" | tee -a "$LOG/timeline.txt"
    show_cmd "$@" > "$LOG/stage$s.log"
    # a stage fails on a non-zero exit status or on an error in its log (as in run_codiesp.sh)
    if ! "$@" >> "$LOG/stage$s.log" 2>&1 || grep -q -E "$ERR_RE" "$LOG/stage$s.log"; then
        echo "=== stage$s FAILED $(date -u +%FT%TZ); see $LOG/stage$s.log" | tee -a "$LOG/timeline.txt"
        exit 1
    fi
    echo "=== stage$s done $(date -u +%FT%TZ)" | tee -a "$LOG/timeline.txt"
}

for model in ${MODEL:-$MODELS}; do
    plant_names "${DATASET_BASE}_full" "$model" "$OUT_BASE"
    STAGE1_LOCAL="$BASE_DIR/$SRC/$STAGE1_OUTPUT_DIR"
    STAGE4_LOCAL="$BASE_DIR/$SRC/$STAGE4_OUTPUT_DIR"
    LOG=${LOGDIR:-$OUT_BASE/runner_logs/${DATASET_SHORT}_$MODEL_SHORT}
    CSV="$CSV_DIR/$DATASET_NAME.csv"
    header="config=$(basename "$CONFIG") MODEL=$model STAGES=\"$STAGES\" SET=\"$SET\" XCUBE_HOME=$XCUBE_HOME"
    header+=" OUT_BASE=$OUT_BASE PLANT_GPU=$PLANT_GPU PLANT_SEED=$PLANT_SEED"
    if [[ $DRYRUN == 1 ]]; then
        echo "# $header"
        echo "# names: DATASET_NAME=$DATASET_NAME DATASET_SHORT=$DATASET_SHORT BASE_DIR=$BASE_DIR MODEL_SHORT=$MODEL_SHORT"
        echo "# env: TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM${PYTORCH_CUDA_ALLOC_CONF:+ PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF}"
        echo "cd $REPO/scripts"
        echo "mkdir -p $XCUBE_HOME/archive"
        echo
    else
        mkdir -p "$XCUBE_HOME/archive" "$LOG"
        echo "=== $header commit=$(git log --oneline -1 2>/dev/null | cut -c1-60)" | tee -a "$LOG/timeline.txt"
    fi

    NEEDS=("$CSV")
    run_stage 1 "LoRA domain adaptation (finetune_llm.py)" launches/launchLLM \
        --source_url="$SOURCE_URL" --data="$DATASET_NAME" --max_length="$S1_MAX_LENGTH" \
        --base_dir="$BASE_DIR" --output_dir="$STAGE1_OUTPUT_DIR" \
        --hub_model_id="$STAGE1_HUB_ID" --model_name="$BASE_MODEL_NAME" \
        --do_fresh_training --num_train_epochs="$S1_EPOCHS" \
        --per_device_train_batch_size="$S1_TRAIN_BS" --per_device_eval_batch_size="$S1_EVAL_BS" \
        --gradient_accumulation_steps="$S1_GRAD_ACCUM" --skip_push_to_hub

    NEEDS=("$CSV" "$STAGE1_LOCAL")
    run_stage 2 "baseline classifier, writes labels_partition.json (multilabel_classify.py)" launches/launchmultilabelclas \
        --source_url="$SOURCE_URL" --data="$DATASET_NAME" --max_length="$CLS_MAX_LENGTH" \
        --base_dir="$BASE_DIR" --output_dir="$STAGE2_OUTPUT_DIR" \
        --hub_model_id="$STAGE1_LOCAL" --model_name="$BASE_MODEL_NAME" \
        --task="multilabel-classify" --do_fresh_training \
        --num_train_epochs="$CLS_EPOCHS" --per_device_train_batch_size="$CLS_TRAIN_BS" --per_device_eval_batch_size="$CLS_EVAL_BS" \
        --learning_rate="$CLS_LR" --final_lr_scheduling="$CLS_FINAL_LR" --warmup_steps="$CLS_WARMUP" \
        --metric_for_best_model="$CLS_SELECT" --rare_threshold="$RARE_THRESHOLD" \
        --label_coverage_frac="$CLS_LABEL_COVERAGE_FRAC" --skip_push_to_hub

    NEEDS=("$CSV" "$BASE_DIR/$SRC/labels_partition.json")
    run_stage 3 "MIG from the training rows (bootl2r.py)" launches/launch_l2rboot \
        --source_url="$SOURCE_URL" --data="$DATASET_NAME" \
        --base_dir="$BASE_DIR" --output_dir="$STAGE3_OUTPUT_DIR" \
        --hub_model_id="$STAGE3_HUB_ID" --bs="$S3_BS" --chnk_sz="$S3_CHNK_SZ" --max_length="$S3_MAX_LENGTH"

    NEEDS=("$CSV" "$STAGE1_LOCAL" "$BASE_DIR/$SRC/$STAGE3_OUTPUT_DIR/${DATASET_SHORT}_tok_rank_per_lbl.ft")
    run_stage 4 "learning-to-rank attention pretraining (learning2rank.py)" launches/launch_l2r_training \
        --source_url="$SOURCE_URL" --data="$DATASET_NAME" \
        --data_l2r_fname_prefix="$DATASET_SHORT" --max_length="$S4_MAX_LENGTH" \
        --base_dir="$BASE_DIR" --l2r_boot_dir="$STAGE3_OUTPUT_DIR" \
        --output_dir="$STAGE4_OUTPUT_DIR" \
        --hub_model_id="$STAGE1_LOCAL" --model_name="$BASE_MODEL_NAME" \
        --do_fresh_training --num_train_epochs="$S4_EPOCHS" --learning_rate="$S4_LR" --warmup_steps="$S4_WARMUP" \
        --metric_for_best_model="$S4_SELECT" \
        --per_device_train_batch_size="$S4_TRAIN_BS" --per_device_eval_batch_size="$S4_EVAL_BS" \
        --gradient_accumulation_steps="$S4_GRAD_ACCUM" --skip_push_to_hub

    NEEDS=("$CSV" "$STAGE4_LOCAL")
    run_stage 5 "PLANT classifier, attention from Stage 4 (multilabel_classify.py)" launches/launchmultilabelclas \
        --source_url="$SOURCE_URL" --data="$DATASET_NAME" --max_length="$CLS_MAX_LENGTH" \
        --base_dir="$BASE_DIR" --output_dir="$STAGE5_OUTPUT_DIR" \
        --hub_model_id="$STAGE4_LOCAL" --model_name="$BASE_MODEL_NAME" \
        --task="multilabel-plantclassify" --do_fresh_training \
        --num_train_epochs="$CLS_EPOCHS" --per_device_train_batch_size="$CLS_TRAIN_BS" --per_device_eval_batch_size="$CLS_EVAL_BS" \
        --learning_rate="$CLS_LR" --final_lr_scheduling="$CLS_FINAL_LR" --warmup_steps="$CLS_WARMUP" \
        --metric_for_best_model="$CLS_SELECT" --rare_threshold="$RARE_THRESHOLD" \
        --label_coverage_frac="$CLS_LABEL_COVERAGE_FRAC" --skip_push_to_hub

    if [[ $DRYRUN != 1 ]]; then echo "=== all stages done for $model $(date -u +%FT%TZ)" | tee -a "$LOG/timeline.txt"; fi
done
