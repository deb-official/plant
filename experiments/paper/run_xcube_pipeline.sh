#!/bin/bash
# The earlier xcube/fastai pipeline (AWD-LSTM language model, learning-to-rank attention, label-attention
# classifier), one config per experiment (configs/*_xcube.env). It calls the scripts in scripts/ through
# accelerate, from scripts/, with each config's settings. README.md says what each config runs and what it needs.
#
# Steps, run in the order given in STEPS:
#   split     python3 splits.py: the data-efficiency training subsets (as launchsplit_*)
#   lm        train_lm.py: trains the language model (launchlm's flags without its --infer=1 and --train_from_ckpt)
#   lm_eval   train_lm.py with launchlm's flags as recorded (validates the saved language model)
#   l2r       train_l2r.py: trains the learning-to-rank model (launchl2rtrain_*'s flags without --infer=1, --trn_frm_cpt)
#   l2r_eval  train_l2r.py with launchl2rtrain_*'s flags as recorded
#   train     train.py or train_mimic3_rare50.py, once per line of the config's training run list
#   eval      the same scripts, once per line of the evaluation run list (lines with --infer 1)
#
# Usage, from experiments/paper/:
#   CONFIG=configs/mimic4_data_efficiency_xcube.env ./run_xcube_pipeline.sh
#   CONFIG=configs/mimic4_data_efficiency_xcube.env STEPS="train eval" KEYS="25 1090" ARMS=plant ./run_xcube_pipeline.sh
#   DRYRUN=1 CONFIG=configs/mimic3_few_xcube.env ./run_xcube_pipeline.sh      # print the commands, run nothing
#
# Environment (all optional except CONFIG):
#   CONFIG      the config: a path, or a path relative to experiments/paper/
#   STEPS       default: the config's XC_STEPS
#   KEYS        launch files to run, by the config's KEY (the training-set size in the data-efficiency configs); default all
#   ARMS        "baseline", "plant" or both; a run line with --plant is the PLANT arm (default "baseline plant")
#   XCUBE_HOME  dataset root, default ~/.xcube: XURLs.MIMIC4 is $XCUBE_HOME/data/mimic4/, and so on
#   OUT_BASE    the scripts' --root_dir (their own default is ".."), relative to scripts/; outputs go to $OUT_BASE/tmp/
#   PLANT_GPU   GPU index, passed to accelerate as --gpu_ids (default 0)
#   PYTHON      interpreter for splits.py (default python3)
#   LOGDIR      this runner's logs (default $OUT_BASE/tmp/runner_logs/<config name>, which git ignores)
#   DRYRUN=1    print every command and the files it reads; run nothing
# The seed cannot be set: train.py, train_mimic3_rare50.py and train_l2r.py call set_seed(1).
# The only flags added to the recorded ones are --root_dir and accelerate's --gpu_ids.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
die() { echo "run_xcube_pipeline.sh: $*" >&2; exit 1; }

: "${CONFIG:?set CONFIG, for example CONFIG=configs/mimic4_data_efficiency_xcube.env}"
if [[ -f $CONFIG ]]; then CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
elif [[ -f $HERE/$CONFIG ]]; then CONFIG="$HERE/$CONFIG"
else die "config not found: $CONFIG"; fi
CFG_NAME=$(basename "$CONFIG" .env)
# shellcheck source=/dev/null
source "$CONFIG"

cd "$REPO/scripts"                      # the launch files ran from scripts/
DRYRUN=${DRYRUN:-0}
STEPS=${STEPS:-$XC_STEPS}
KEYS=${KEYS:-}
ARMS=${ARMS:-"baseline plant"}
export XCUBE_HOME=${XCUBE_HOME:-$HOME/.xcube}
OUT_BASE=${OUT_BASE:-..}
PLANT_GPU=${PLANT_GPU:-0}
PYTHON=${PYTHON:-python3}
LOGDIR=${LOGDIR:-$OUT_BASE/tmp/runner_logs/$CFG_NAME}
ERR_RE='Traceback \(most recent call last\)|CUDA out of memory|^Exception:|not found!'
ACCEL=(accelerate launch --mixed_precision=fp16 --num_processes=1 --gpu_ids "$PLANT_GPU")

data_folder() {   # the folder untar_xxx(XURLs.<NAME>) returns, under $XCUBE_HOME/data (xcube/data/external.py)
    case ${1#XURLs.} in
        MIMIC3) echo mimic3 ;;                MIMIC3_DEMO) echo mimic3_demo ;;
        MIMIC3_L2R) echo mimic3_l2r ;;        MIMIC3_L2R_DEMO) echo mimic3_l2r_demo ;;
        MIMIC4) echo mimic4 ;;                MIMIC4_DEMO) echo mimic4_demo ;;
        MIMIC4_L2R) echo mimic4_l2r ;;
        *) die "no data folder known for $1" ;;
    esac
}

quote_arg() {     # one argument as a shell word: bare when safe, else quoted after its --key=
    local a=$1 safe='^[A-Za-z0-9_./:=@%+,-]*$' k="" v=$1
    if [[ $a =~ $safe ]]; then printf '%s' "$a"; return; fi
    if [[ $a == --*=* ]]; then k="${a%%=*}="; v=${a#*=}; fi
    if [[ $v != *"'"* ]]; then printf "%s'%s'" "$k" "$v"
    elif [[ $v != *[\"\$\`\\]* ]]; then printf '%s"%s"' "$k" "$v"
    else printf '%q' "$a"; fi
}
show_cmd() {      # the command up to the script on one line, then one argument per line
    local a h="" b="" inhead=1
    for a in "$@"; do
        if (( inhead )); then
            h+="${h:+ }$(quote_arg "$a")"
            if [[ $a == *.py ]]; then inhead=0; fi
        else
            b+=$' \\\n    '"$(quote_arg "$a")"
        fi
    done
    printf '%s%s\n' "$h" "$b"
}

NEEDS=()
need() {          # one input file; any of the given paths will do
    local IFS='|'
    NEEDS+=("$*")
}
report_needs() {  # DRYRUN: list the inputs; otherwise stop when one is missing
    local item p ok
    local -a alts=() missing=()
    for item in ${NEEDS[@]+"${NEEDS[@]}"}; do
        if [[ $DRYRUN == 1 ]]; then echo "#   needs ${item//|/ or }"; continue; fi
        IFS='|' read -r -a alts <<< "$item"
        ok=0
        for p in "${alts[@]}"; do if [[ -e $p ]]; then ok=1; fi; done
        if (( ! ok )); then missing+=("${item//|/ or }"); fi
    done
    if (( ${#missing[@]} )); then
        printf '  missing: %s\n' "${missing[@]}" >&2
        die "inputs missing for $1 (docs/reproduce/mimic.md says where each file comes from)"
    fi
}

run_cmd() {       # $1 = log name, the rest = the command
    local name=$1
    shift
    report_needs "$name"
    if [[ $DRYRUN == 1 ]]; then show_cmd "$@"; echo; return 0; fi
    mkdir -p "$LOGDIR"
    echo "=== $name start $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"
    show_cmd "$@" > "$LOGDIR/$name.log"
    if ! "$@" >> "$LOGDIR/$name.log" 2>&1 || grep -q -E "$ERR_RE" "$LOGDIR/$name.log"; then
        echo "=== $name FAILED $(date -u +%FT%TZ); see $LOGDIR/$name.log" | tee -a "$LOGDIR/timeline.txt"
        exit 1
    fi
    echo "=== $name done $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"
}

argval() {        # the value of --$1=... among the remaining arguments
    local key=$1 a
    shift
    for a in "$@"; do if [[ $a == "--$key="* ]]; then printf '%s' "${a#*=}"; return 0; fi; done
    return 1
}
TRAIN_ARGS=()
train_mode() {    # recorded validation-only flags -> training: --infer=1 becomes --infer=0, the resume flags go
    local a
    TRAIN_ARGS=()
    for a in "$@"; do
        case $a in
            --infer=1) TRAIN_ARGS+=(--infer=0) ;;
            --train_from_ckpt|--trn_frm_cpt) ;;
            *) TRAIN_ARGS+=("$a") ;;
        esac
    done
}

# ---------------------------------------------------------------- the classifier (train.py, train_mimic3_rare50.py)
CLS_VARS="KEY SCRIPT SOURCE_URL SOURCE_URL_L2R DATA LOWSHOT RARECODES_FNAME FILES_LM FILES_L2R EPOCHS LRS_LINATTN
 LRS_PLANT UNFREEZE_L2R UNFREEZE_LM_DECODER SGDR_N_CYCLES LRS_SGDR_LINATTN LRS_SGDR_PLANT WD_LINATTN WD_PLANT
 WD_MUL_PLANT STATIC_INATTN BS ATTN_INIT METRICS TRN_FRM_CPT PASS_NO_RUNNING_DECODER READD_UNFREEZE_L2R
 fname plant infer diff_inattn lin_sgdr_lr0 l2r_sgdr_lr0 no_running_decoder data unfreeze_l2r"

expand() {        # $lin_sgdr_lr0, $l2r_sgdr_lr0 and $data inside a value, as the launch file's shell expanded them
    local s=$1
    s=${s//'$lin_sgdr_lr0'/${lin_sgdr_lr0-}}
    s=${s//'$l2r_sgdr_lr0'/${l2r_sgdr_lr0-}}
    s=${s//'$data'/${data-}}
    printf '%s' "$s"
}

CMD=()
cls_command() {   # $1 = launch file, the rest = its options from the run list; sets CMD, NEEDS, KEY, ARM, fname
    local launch=${1##*/} opts
    shift
    opts=" $* "
    # shellcheck disable=SC2086
    unset $CLS_VARS
    cls_shared
    cls_launch_file "$launch" || die "$CFG_NAME has no values for $launch"
    while [[ $# -gt 0 ]]; do                       # scripts/param_parser.sh: the same options, the same effects
        case $1 in
            -t|--data) data=$2; shift 2 ;;
            -f|--fname) fname=$2; shift 2 ;;
            -p|--plant) plant=true; shift ;;
            -nd|--no_running_decoder) no_running_decoder=true; shift ;;
            -ul|--unfreeze_l2r) unfreeze_l2r=true; shift ;;
            -d|--diff_inattn) diff_inattn=$2; shift 2 ;;
            -l|--l2r_sgdr_lr0) l2r_sgdr_lr0=$2; shift 2 ;;
            --lin_sgdr_lr0) lin_sgdr_lr0=$2; shift 2 ;;
            -i|--infer)
                [[ $2 == 0 || $2 == 1 ]] || die "Invalid value for --infer: $2. Should be 0 or 1."
                infer=$2; shift 2 ;;
            *) die "Unknown option in a $launch line: $1" ;;
        esac
    done
    ARM=baseline
    if [[ $plant == true ]]; then ARM=plant; fi
    CMD=("${ACCEL[@]}" "$SCRIPT" --source_url="$SOURCE_URL" --source_url_l2r="$SOURCE_URL_L2R" --data="$(expand "$DATA")")
    if (( LOWSHOT )); then CMD+=(--lowshot); fi
    CMD+=(--rarecodes_fname="$RARECODES_FNAME" --files_lm="$FILES_LM" --files_l2r="$FILES_L2R"
          --fp16 --workers=16 --track_train --log --lm)
    if (( PASS_NO_RUNNING_DECODER )); then CMD+=(--no_running_decoder="$no_running_decoder"); fi
    CMD+=(--epochs="$EPOCHS" --lrs_linattn="$LRS_LINATTN" --lrs_plant="$LRS_PLANT" --fit_sgdr)
    if (( UNFREEZE_L2R )); then CMD+=(--unfreeze_l2r); fi
    if (( UNFREEZE_LM_DECODER )); then CMD+=(--unfreeze_lm_decoder); fi
    CMD+=(--sgdr_n_cycles="$SGDR_N_CYCLES"
          --lrs_sgdr_linattn="$(expand "$LRS_SGDR_LINATTN")" --lrs_sgdr_plant="$(expand "$LRS_SGDR_PLANT")"
          --wd_linattn="$WD_LINATTN" --wd_plant="$WD_PLANT" --wd_mul_plant="$WD_MUL_PLANT"
          --static_inattn="$STATIC_INATTN" --diff_inattn="$diff_inattn" --bs="$BS" --save_model --fname="$fname"
          --runs=1 --plant="$plant" --attn_init="$ATTN_INIT" --infer="$infer" --metrics="$METRICS")
    if (( TRN_FRM_CPT )); then CMD+=(--trn_frm_cpt); fi
    if (( READD_UNFREEZE_L2R )) && [[ $opts == *--unfreeze_l2r* ]]; then CMD+=(--unfreeze_l2r); fi
    CMD+=(--root_dir="$OUT_BASE")

    # what the script reads (train.py links the LM and L2R files into $OUT_BASE/tmp/models/ when they are not there)
    local src lsrc models="$OUT_BASE/tmp/models" lm0 lm1 lm2 r0 r1 r2
    src="$XCUBE_HOME/data/$(data_folder "$SOURCE_URL")"
    lsrc="$XCUBE_HOME/data/$(data_folder "$SOURCE_URL_L2R")"
    IFS=, read -r lm0 lm1 lm2 <<< "$FILES_LM"
    IFS=, read -r r0 r1 r2 <<< "$FILES_L2R"
    NEEDS=()
    need "$src/$(expand "$DATA").csv"
    need "$src/$lm2"
    need "$models/$lm0" "$src/$lm0"
    if [[ $plant == true ]]; then
        need "$models/$lm1" "$src/$lm1"
        need "$models/$r0" "$lsrc/$r0"
        need "$models/$r1" "$lsrc/$r1"
        need "$models/$r2" "$lsrc/$r2"
    fi
    if [[ $infer == 1 ]]; then need "$models/$fname.pth"; fi
}

run_list() {      # $1 = train or eval
    local kind=$1 line n=0
    local -a lines=() w=()
    if [[ $kind == train ]]; then lines=("${TRAIN_RUNS[@]}")
    elif (( ${EVAL_FROM_TRAIN:-0} )); then for line in "${TRAIN_RUNS[@]}"; do lines+=("$line --infer 1"); done
    elif (( ${#EVAL_RUNS[@]} )); then lines=("${EVAL_RUNS[@]}")
    else die "$CFG_NAME has no evaluation run list"; fi
    for line in "${lines[@]}"; do
        read -r -a w <<< "$line"
        cls_command "${w[@]}"
        if [[ " $ARMS " != *" $ARM "* ]]; then continue; fi
        if [[ -n $KEYS && " $KEYS " != *" $KEY "* ]]; then continue; fi
        n=$((n + 1))
        if [[ $DRYRUN == 1 ]]; then echo "# [$kind] $KEY $ARM: $line"; fi
        run_cmd "${kind}_$fname" "${CMD[@]}"
    done
    if (( ! n )); then echo "# [$kind] no run line selected (KEYS=${KEYS:-all} ARMS=$ARMS)"; fi
}

# ---------------------------------------------------------------- steps
if [[ $DRYRUN == 1 ]]; then
    echo "# config  $CONFIG"
    echo "# steps   $STEPS    KEYS=${KEYS:-all}    ARMS=$ARMS"
    echo "# env     XCUBE_HOME=$XCUBE_HOME OUT_BASE=$OUT_BASE PLANT_GPU=$PLANT_GPU"
    echo "cd $REPO/scripts"
    echo "mkdir -p $XCUBE_HOME/archive"
    echo
else
    mkdir -p "$XCUBE_HOME/archive" "$LOGDIR"
    echo "=== $CFG_NAME: STEPS=\"$STEPS\" KEYS=\"${KEYS:-all}\" ARMS=\"$ARMS\" XCUBE_HOME=$XCUBE_HOME OUT_BASE=$OUT_BASE" \
         "PLANT_GPU=$PLANT_GPU commit=$(git log --oneline -1 2>/dev/null | cut -c1-60)" | tee -a "$LOGDIR/timeline.txt"
fi

for step in $STEPS; do
    NEEDS=()
    case $step in
    split)
        [[ -n ${SPLIT_ARGS+x} ]] || die "$CFG_NAME records no split step"
        if [[ $DRYRUN == 1 ]]; then echo "# [split]"; fi
        need "$XCUBE_HOME/data/$(data_folder "$(argval source_url "${SPLIT_ARGS[@]}")")/$(argval data "${SPLIT_ARGS[@]}").csv"
        run_cmd split "$PYTHON" splits.py "${SPLIT_ARGS[@]}" ;;
    lm|lm_eval)
        [[ -n ${LM_ARGS+x} ]] || die "$CFG_NAME records no language-model step (no launch file for it)"
        if [[ $DRYRUN == 1 ]]; then echo "# [$step]"; fi
        need "$XCUBE_HOME/data/$(data_folder "$(argval source_url "${LM_ARGS[@]}")")/$(argval data "${LM_ARGS[@]}").csv"
        if [[ $step == lm ]]; then train_mode "${LM_ARGS[@]}"; args=("${TRAIN_ARGS[@]}")
        else args=("${LM_ARGS[@]}"); need "$OUT_BASE/tmp/models/$(argval fname "${LM_ARGS[@]}").pth"; fi
        run_cmd "$step" "${ACCEL[@]}" train_lm.py "${args[@]}" --root_dir="$OUT_BASE" ;;
    l2r|l2r_eval)
        [[ -n ${L2R_ARGS+x} ]] || die "$CFG_NAME records no learning-to-rank step"
        if [[ $DRYRUN == 1 ]]; then echo "# [$step]"; fi
        need "$XCUBE_HOME/data/$(data_folder "$(argval source_url "${L2R_ARGS[@]}")")/$(argval data "${L2R_ARGS[@]}").ft"
        if [[ $step == l2r ]]; then train_mode "${L2R_ARGS[@]}"; args=("${TRAIN_ARGS[@]}")
        else
            args=("${L2R_ARGS[@]}")
            need "$OUT_BASE/tmp/models/$(argval fname "${L2R_ARGS[@]}")_$(argval model_algo "${L2R_ARGS[@]}").pth"
        fi
        run_cmd "$step" env ${L2R_ENV[@]+"${L2R_ENV[@]}"} "${ACCEL[@]}" train_l2r.py "${args[@]}" --root_dir="$OUT_BASE" ;;
    train|eval)
        run_list "$step" ;;
    *) die "unknown step $step (split, lm, lm_eval, l2r, l2r_eval, train, eval)" ;;
    esac
done
if [[ $DRYRUN != 1 ]]; then echo "=== $CFG_NAME: all steps done $(date -u +%FT%TZ)" | tee -a "$LOGDIR/timeline.txt"; fi
