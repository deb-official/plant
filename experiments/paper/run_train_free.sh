#!/bin/bash
# The training-free extract-then-link LLM of RQ6 on MIMIC-IV-few (configs/mimic4_few_train_free.env), as
# scripts/run_train_free_baseline.sh runs it: each model, each prompting regime, scripts/train_free_baseline.py --do all.
# An off-the-shelf instruct LLM lists each test note's diagnoses and procedures (no label list, zero or two fixed
# in-context examples), SapBERT links the phrases to the code titles, and the bucketed precision@k of the trained
# models scores the ranking. Greedy decoding: there is no seed.
#
# Usage, from experiments/paper/:
#   CONFIG=configs/mimic4_few_train_free.env ./run_train_free.sh
#   CONFIG=configs/mimic4_few_train_free.env MODEL=meta-llama/Llama-3.1-8B-Instruct MODES=few ./run_train_free.sh
#   DRYRUN=1 CONFIG=configs/mimic4_few_train_free.env ./run_train_free.sh      # print the commands, run nothing
#
# Environment (all optional except CONFIG):
#   CONFIG      the config: a path, or a path relative to experiments/paper/
#   MODEL       one model; default: the config's TF_MODELS in turn
#   MODES       prompting regimes, default the config's TF_MODES ("zero few")
#   XCUBE_HOME  dataset root, default ~/.xcube; the CSV is $XCUBE_HOME/data/mimic4_demo/mimic4_icd10_few.csv
#   OUT_BASE    --base_dir of the LLM run whose Stage 2 wrote labels_partition.json (default: the config's TF_LLM_BASE_DIR)
#   CACHE_DIR   where mentions, embeddings and metrics go (default $OUT_BASE/train_free_cache), relative to scripts/.
#               It holds phrases taken from the notes: keep it out of git (run_train_free_baseline.sh's default,
#               ./train_free_cache in scripts/, is not ignored; $OUT_BASE under ../tmp_* is)
#   PLANT_GPU   GPU index, as CUDA_VISIBLE_DEVICES (default 0)
#   LOGDIR      this runner's logs (default $CACHE_DIR/runner_logs)
#   DRYRUN=1    print the commands; run nothing
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
die() { echo "run_train_free.sh: $*" >&2; exit 1; }

: "${CONFIG:?set CONFIG, for example CONFIG=configs/mimic4_few_train_free.env}"
if [[ -f $CONFIG ]]; then CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
elif [[ -f $HERE/$CONFIG ]]; then CONFIG="$HERE/$CONFIG"
else die "config not found: $CONFIG"; fi
# shellcheck source=/dev/null
source "$CONFIG"

cd "$REPO/scripts"                      # run_train_free_baseline.sh runs from scripts/
DRYRUN=${DRYRUN:-0}
export XCUBE_HOME=${XCUBE_HOME:-$HOME/.xcube}
PLANT_GPU=${PLANT_GPU:-0}
OUT_BASE=${OUT_BASE:-$TF_LLM_BASE_DIR}
CACHE_DIR=${CACHE_DIR:-$OUT_BASE/train_free_cache}
LOGDIR=${LOGDIR:-$CACHE_DIR/runner_logs}
MODES=${MODES:-$TF_MODES}
export TOKENIZERS_PARALLELISM=False
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # both set by run_train_free_baseline.sh
case ${TF_SOURCE_URL#XURLs.} in
    MIMIC4_DEMO) FOLDER=mimic4_demo ;;
    *) die "no data folder known for $TF_SOURCE_URL" ;;
esac
DATA_CSV="$XCUBE_HOME/data/$FOLDER/$TF_DATA_CSV"
PARTITION="$OUT_BASE/${TF_SOURCE_URL#XURLs.}/labels_partition.json"   # Stage 2 writes it to <base_dir>/<dataset>/

quote_arg() {     # one argument as a shell word: bare when safe, else escaped by printf %q
    local a=$1 safe='^[A-Za-z0-9_./:=@%+,-]*$'
    if [[ $a =~ $safe ]]; then printf '%s' "$a"; else printf '%q' "$a"; fi
}
show_cmd() {
    local a out=""
    for a in "$@"; do out+="${out:+ }$(quote_arg "$a")"; done
    printf '%s\n' "$out"
}

if [[ $DRYRUN == 1 ]]; then
    echo "# config  $CONFIG"
    echo "# env     XCUBE_HOME=$XCUBE_HOME OUT_BASE=$OUT_BASE CACHE_DIR=$CACHE_DIR PLANT_GPU=$PLANT_GPU" \
         "TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
    echo "#   needs $DATA_CSV"
    echo "#   needs $PARTITION"
    echo "cd $REPO/scripts"
else
    for f in "$DATA_CSV" "$PARTITION"; do [[ -e $f ]] || die "missing $f (see docs/reproduce/mimic.md)"; done
    mkdir -p "$CACHE_DIR" "$LOGDIR"
fi

for model in ${MODEL:-$TF_MODELS}; do
    for mode in $MODES; do
        cmd=(env CUDA_VISIBLE_DEVICES="$PLANT_GPU" python3 train_free_baseline.py --model "$model" --mode "$mode"
             --do "$TF_DO" --cache_dir "$CACHE_DIR" --data_csv "$DATA_CSV" --partition "$PARTITION")
        if [[ $DRYRUN == 1 ]]; then show_cmd "${cmd[@]}"; continue; fi
        name="tf_${model##*/}_$mode"
        echo "=== $name start $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"
        if ! "${cmd[@]}" > "$LOGDIR/$name.log" 2>&1 || grep -q "Traceback (most recent call last)" "$LOGDIR/$name.log"; then
            echo "=== $name FAILED $(date -u +%FT%TZ); see $LOGDIR/$name.log" | tee -a "$LOGDIR/timeline.txt"
            exit 1
        fi
        echo "=== $name done $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"
    done
done
