#!/usr/bin/env bash
# One arm of the PLANT redesign (docs/design-paths/README.md) on CodiEsp or EURLEX57K, on one GPU, without Slurm.
# It replaces the cluster batch scripts the arms first ran with and reproduces their environment switches and stage
# sequences. experiments/redesign/README.md lists the arms, the order to run them in, and an example.
#
#   DATASET=eurlex57k SEED=1 ARM=w1d bash experiments/redesign/run_arm.sh
#   ARM=list bash experiments/redesign/run_arm.sh                         # the arms
#   DRYRUN=1 DATASET=... SEED=... ARM=... bash experiments/redesign/run_arm.sh   # print the commands; run nothing
#
# Inputs      DATASET   codiesp | eurlex57k
#             SEED      1, 2, ... (PLANT_SEED of every stage)
#             ARM       see ARM=list
#             MODEL     Hugging Face id (default Qwen/Qwen3-8B on EURLEX57K, mistralai/Mistral-7B-Instruct-v0.3 on CodiEsp)
#             TAG       suffix for an arm's names (not for the planting steps, which are shared by name)
# Locations   PLANT_REPO   the repository (default: two levels above this file)
#             XCUBE_HOME   data root; the CSVs are <XCUBE_HOME>/data/{eurlex57k,codiesp}/ (default $HOME/.xcube)
#             OUT_BASE     every output and log of the runner (default <PLANT_REPO>/tmp_redesign)
#             HF_HOME      Hugging Face cache (unset: the library's default); HF_OFFLINE=1 on nodes without internet
#             GPU          GPU index the launch wrappers get as PLANT_GPU (default 0)
#             CODIESP_RUN  CodiEsp: this seed's run_codiesp.sh output base (Stage 1 adapter, stored Stage 2 and 4, partition);
#                          default <PLANT_REPO>/tmp_codiesp_s<SEED> (Llama: tmp_codiesp_llama_s<SEED>), as run_codiesp_seeds.sh
#             STAGE1_DIR   CodiEsp: the Stage 1 adapter (default <CODIESP_RUN>/CODIESP/<model>_codiesp_icd10)
#             PARTITION    the labels_partition.json all arms of a dataset share (EURLEX57K default
#                          <OUT_BASE>/eurlex57k_labels_partition.json, written by the first baseline arm; CodiEsp default
#                          <CODIESP_RUN>/CODIESP/labels_partition.json)
#             S4DIR        a Stage 4 output to use instead of the runner's own planting (Stage 5 arms)
#             VENV         a virtual environment to activate first; PY the Python (default python3)
# Other       SIGMA        W1 arms: sigma instead of the planting's measured sigma_m1.txt (1.5 reproduces the Qwen3-8B record)
#             EP_CLS, EP_L2R  epochs of Stages 2/5 and 4 (defaults: as recorded); SNAPSHOT=0 runs the repository's code in
#                          place instead of a copy taken at the start
set -euo pipefail

die() { echo "run_arm.sh: $*" >&2; exit 2; }

arm_list() {
  cat <<'EOF'
EURLEX57K (DATASET=eurlex57k; MODEL default Qwen/Qwen3-8B; Stages 2 and 5: 9 epochs, dev only)
  planting steps, once per model and seed (s3 first; they need the labels partition of a baseline arm):
    s3              Stage 3: MIG from the training documents (MIG=train), one pass
    s4_lora         Stage 4 as run: LoRA and label queries train, 6 epochs           (for plant*, pmha*, pbias_v2a, bs4_v2a)
    s4_frozen       Stage 4 on the frozen LLM, PLANT_FIX=idcg, 2 epochs; then M1-M3, writes sigma_m1.txt
                                                                                      (for plant_f_v2b, t9, w1*, t30, t60, temp8p, a1)
    s4_f3           F3: frozen LLM, PLANT_FIX=idcg,notail,padmask, 2 epochs; then M1-M3          (for f3_w1d, f3_a1)
    s4_r3           R3: LoRA trains, PLANT_FIX=idcg,notail,padmask, 2 epochs                      (for r3_w1d)
    s4_mha          planted MHA: frozen LLM, PLANT_L2R_HEAD=mha,dropunseen, PLANT_FIX=idcg,notail, 3 epochs
                                                                                      (for bplanted_*)
  baseline (Stage 2):   base  base_v2  base_v2a  base_v2b      option sets asrun / v2 / v2a / v2b
                        bs4_v2a                                the baseline's head on s4_lora's LoRA trunk, v2a
  PLANT (Stage 5):      plant  plant_v2  plant_v2a             on s4_lora
                        plant_f_v2b                            on s4_frozen, v2b (the waves' reference)
                        pmha  pmha_v2  pmha_v2a                PLANT_HEAD=mha (zero-initialised 8-head branch), s4_lora
                        pbias_v2a                              PLANT_HEAD=bias (PLANT-B), s4_lora, v2a
                        t9                                     PLANT_HEAD=mask,temp=9, s4_frozen, v2b
                        w1a w1b w1c w1d w1e                    wave 1 on s4_frozen, v2b: ladder,tau0=sigma/8 |
                                                               vo,nospec,temp=sigma | nospec,temp=sigma |
                                                               nospec,temp=3 sigma (W1-D) | nospec (tau 1)
                        t30  t60                               nospec,temp=2 sigma | 4 sigma (temperature screen)
                        temp8p                                 nospec,temp=3 sigma,temp8p=2 sigma
                        a1                                     A1 on s4_frozen: sigma measured first, nospec at 3 sigma
                                                               with qnorm; stops before training if the spread is < 1.5
                        f3_w1d  f3_a1                          W1-D's head / A1 on s4_f3 (sigma measured first)
                        r3_w1d                                 W1-D's head on s4_r3 (sigma measured first, LoRA applied)
  baseline head from planted heads (Stage 2):  bplanted_ladder  bplanted_flat   from s4_mha, v2b
  generic:   ptemp   Stage 5 with PLANT_HEAD=$PH on PLANTING=lora|frozen|f3|r3 (default frozen), OPTSET (default v2b);
                     TAU_SIGMA_MULT=m measures sigma first and sets PH=nospec,temp=<m sigma>; QNORM=1 adds A1's gate
             pbase   Stage 2 with PLANT_BASE_HEAD=$BH, OPTSET (default v2b); SCORER=<planting> sets PLANT_SCORER
CodiEsp (DATASET=codiesp; MODEL default mistralai/Mistral-7B-Instruct-v0.3; Stages 2 and 5: 20 epochs)
  c1          rule R1: Stage 3 (neighbour MIG, two passes), Stage 4 on the frozen Stage 1 trunk, Stage 5 with the
              q/v LoRA only, v2b; dev only
  r3          R3: Stage 3, Stage 4 (LoRA trains, idcg,notail,padmask), Stage 5 twice, v2b, dev only:
              (a) the as-run head, (b) W1-D's head at 3 sigma measured on this planting
  replant     the pre-registered re-planting: Stage 3, Stage 4 (frozen LLM, idcg), Stage 5 exactly as run_codiesp.sh
              (it writes dev and test predictions; the pre-registration scored dev only)
  base_v2b    Stage 2 from the seed's Stage 1 adapter, v2b, dev only (no run recorded)
  plant_v2b   Stage 5 from the seed's stored Stage 4, v2b, dev only (no run recorded)
Option sets (OPTSET): asrun = no switch; v2a = PLANT_FIX=idcg,logits32,notail;
  v2 = v2a + PLANT_OPT=head_lr=3e-4,eps=1e-8,clip=0,fp32=1; v2b = v2a + PLANT_OPT=head_lr=3e-5,eps=1e-8,clip=0,fp32=1
EOF
}

ARM=${ARM:-}
[ "$ARM" = list ] && { arm_list; exit 0; }
DRYRUN=${DRYRUN:-0}
case "$DRYRUN" in 0|1) ;; *) die "DRYRUN must be 0 or 1" ;; esac
DATASET=${DATASET:-}
SEED=${SEED:-}
[ -n "$ARM" ] || die "set ARM (ARM=list shows the arms)"
case "$SEED" in ''|*[!0-9]*|0) die "SEED must be a positive integer" ;; esac

# ------------------------------------------------------------------------------------------------ locations
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PLANT_REPO=${PLANT_REPO:-$(cd "$HERE/../.." && pwd)}
XCUBE_HOME=${XCUBE_HOME:-$HOME/.xcube}
OUT_BASE=${OUT_BASE:-$PLANT_REPO/tmp_redesign}
GPU=${GPU:-0}
PY=${PY:-python3}
HF_OFFLINE=${HF_OFFLINE:-0}
SNAPSHOT=${SNAPSHOT:-1}
TAG=${TAG:-}
case "$HF_OFFLINE" in 0|1) ;; *) die "HF_OFFLINE must be 0 or 1" ;; esac
case "$SNAPSHOT" in 0|1) ;; *) die "SNAPSHOT must be 0 or 1" ;; esac
abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/$1" ;; esac; }   # the steps run in scripts/
PLANT_REPO=$(abspath "$PLANT_REPO"); XCUBE_HOME=$(abspath "$XCUBE_HOME"); OUT_BASE=$(abspath "$OUT_BASE")
for v in CSV CODIESP_RUN STAGE1_DIR PARTITION S4DIR VENV HF_HOME; do
  eval "val=\${$v:-}"
  if [ -n "$val" ]; then eval "$v=\$(abspath \"\$val\")"; fi
done

# ------------------------------------------------------------------------------------------------ the dataset
case "$DATASET" in
  eurlex57k)
    SRC=XURLs.EURLEX57K; DATA=eurlex57k_full; DS=eurlex57k; ROOT=EURLEX57K
    CSV=${CSV:-$XCUBE_HOME/data/eurlex57k/eurlex57k_full.csv}
    MODEL=${MODEL:-Qwen/Qwen3-8B}; EP_CLS=${EP_CLS:-9}; EP_CLS_REC=9 ;;
  codiesp)
    SRC=XURLs.CODIESP; DATA=codiesp_icd10_full; DS=codiesp_icd10; ROOT=CODIESP
    CSV=${CSV:-$XCUBE_HOME/data/codiesp/codiesp_icd10_full.csv}
    MODEL=${MODEL:-mistralai/Mistral-7B-Instruct-v0.3}; EP_CLS=${EP_CLS:-20}; EP_CLS_REC=20 ;;
  *) die "DATASET must be codiesp or eurlex57k" ;;
esac

model_short() {   # as setup_plant_names.sh: Qwen/Qwen3-8B -> qwen38b, mistralai/... -> mistral7b, meta-llama/... -> llama8b
  local prov=${1%%/*} name=${1#*/} size typ
  size=$(printf '%s\n' "$name" | grep -oE '[0-9]+[BMG]' | head -1 | tr '[:upper:]' '[:lower:]') || true
  typ=$(printf '%s\n' "$name" | cut -d- -f1 | tr '[:upper:]' '[:lower:]')
  case "$prov" in
    mistralai) echo "mistral$size" ;;
    meta-llama) echo "llama$size" ;;
    deepseek-ai) echo "deepseek$size" ;;
    *) echo "$typ$size" ;;
  esac
}
MS=$(model_short "$MODEL")
TREE=$OUT_BASE/${DS}_${MS}_s$SEED          # one tree per dataset, model and seed
PLANTD=$TREE/plant/$ROOT                   # EURLEX57K plantings (Stages 3 and 4), shared by the arms of this tree
S3=${DS}_l2rboot_${MS}_s$SEED
if [ "$DATASET" = codiesp ]; then
  case "$MS" in mistral7b) cr=$PLANT_REPO/tmp_codiesp_s$SEED ;; llama8b) cr=$PLANT_REPO/tmp_codiesp_llama_s$SEED ;;
                *) cr=$PLANT_REPO/tmp_codiesp_${MS}_s$SEED ;; esac
  CODIESP_RUN=${CODIESP_RUN:-$cr}
  STAGE1_DIR=${STAGE1_DIR:-$CODIESP_RUN/CODIESP/${MS}_codiesp_icd10}
  PARTITION=${PARTITION:-$CODIESP_RUN/CODIESP/labels_partition.json}
else
  PARTITION=${PARTITION:-$OUT_BASE/${DS}_labels_partition.json}
fi

s4name() {   # the Stage 4 output dir of a planting
  case "$1" in
    lora) echo "${DS}_l2rtrain_${MS}_s$SEED" ;;
    frozen|f3|r3|mha) echo "${DS}_l2rtrain_$1_${MS}_s$SEED" ;;
    *) die "unknown planting $1 (lora, frozen, f3, r3, mha)" ;;
  esac
}
planting_dir() {   # sets S4D: S4DIR if given, else the runner's planting of that kind ("stored": CodiEsp's run_codiesp.sh output)
  if [ -n "${S4DIR:-}" ]; then S4D=$S4DIR
  elif [ "$1" = stored ]; then S4D=$CODIESP_RUN/CODIESP/${DS}_l2rtrain_${MS}_s$SEED
  else S4D=$PLANTD/$(s4name "$1"); fi
}

# ------------------------------------------------------------------------------------------------ the arm table
U_PLANTING=${PLANTING:-}; U_OPTSET=${OPTSET:-}; U_SCORER=${SCORER:-}; U_PH=${PH:-}; U_BH=${BH:-}   # generic arms only
KIND=""; STEP=""; PLANTING=""; OPTSET=""; HEADSPEC=""; BHSPEC=""; MEASURE=""; QN=0; HUBKIND=model; PLANTED=0
case "$DATASET:$ARM" in
  eurlex57k:s3)        KIND=plant; STEP=s3 ;;
  eurlex57k:s4_lora)   KIND=plant; STEP=lora ;;
  eurlex57k:s4_frozen) KIND=plant; STEP=frozen ;;
  eurlex57k:s4_f3)     KIND=plant; STEP=f3 ;;
  eurlex57k:s4_r3)     KIND=plant; STEP=r3 ;;
  eurlex57k:s4_mha)    KIND=plant; STEP=mha ;;
  eurlex57k:base)      KIND=stage2; OPTSET=asrun ;;
  eurlex57k:base_v2)   KIND=stage2; OPTSET=v2 ;;
  eurlex57k:base_v2a)  KIND=stage2; OPTSET=v2a ;;
  eurlex57k:base_v2b)  KIND=stage2; OPTSET=v2b ;;
  eurlex57k:bs4_v2a)   KIND=stage2; OPTSET=v2a; HUBKIND=ground; PLANTING=lora ;;
  eurlex57k:plant)     KIND=stage5; PLANTING=lora; OPTSET=asrun ;;
  eurlex57k:plant_v2)  KIND=stage5; PLANTING=lora; OPTSET=v2 ;;
  eurlex57k:plant_v2a) KIND=stage5; PLANTING=lora; OPTSET=v2a ;;
  eurlex57k:plant_f_v2b) KIND=stage5; PLANTING=frozen; OPTSET=v2b ;;
  eurlex57k:pmha)      KIND=stage5; PLANTING=lora; OPTSET=asrun; HEADSPEC=mha ;;
  eurlex57k:pmha_v2)   KIND=stage5; PLANTING=lora; OPTSET=v2; HEADSPEC=mha ;;
  eurlex57k:pmha_v2a)  KIND=stage5; PLANTING=lora; OPTSET=v2a; HEADSPEC=mha ;;
  eurlex57k:pbias_v2a) KIND=stage5; PLANTING=lora; OPTSET=v2a; HEADSPEC=bias ;;
  eurlex57k:t9)        KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=mask,temp=9 ;;
  eurlex57k:w1a)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=ladder,tau0=@0.125 ;;
  eurlex57k:w1b)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=vo,nospec,temp=@1 ;;
  eurlex57k:w1c)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=nospec,temp=@1 ;;
  eurlex57k:w1d)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=nospec,temp=@3 ;;
  eurlex57k:w1e)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=nospec ;;
  eurlex57k:t30)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=nospec,temp=@2 ;;
  eurlex57k:t60)       KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=nospec,temp=@4 ;;
  eurlex57k:temp8p)    KIND=stage5; PLANTING=frozen; OPTSET=v2b; HEADSPEC=nospec,temp=@3,temp8p=@2 ;;
  eurlex57k:a1)        KIND=stage5; PLANTING=frozen; OPTSET=v2b; MEASURE=zero; QN=1; TAU_SIGMA_MULT=3 ;;
  eurlex57k:f3_w1d)    KIND=stage5; PLANTING=f3; OPTSET=v2b; MEASURE=zero; TAU_SIGMA_MULT=3 ;;
  eurlex57k:f3_a1)     KIND=stage5; PLANTING=f3; OPTSET=v2b; MEASURE=zero; QN=1; TAU_SIGMA_MULT=3 ;;
  eurlex57k:r3_w1d)    KIND=stage5; PLANTING=r3; OPTSET=v2b; MEASURE=nonzero; TAU_SIGMA_MULT=3 ;;
  eurlex57k:bplanted_ladder) KIND=stage2; PLANTING=mha; OPTSET=v2b; BHSPEC=planted,pscale=ladder; PLANTED=1 ;;
  eurlex57k:bplanted_flat)   KIND=stage2; PLANTING=mha; OPTSET=v2b; BHSPEC=planted,pscale=flat; PLANTED=1 ;;
  eurlex57k:ptemp)
    KIND=stage5; PLANTING=${U_PLANTING:-frozen}; OPTSET=${U_OPTSET:-v2b}; HEADSPEC=$U_PH
    case "$PLANTING" in lora|frozen|f3|r3) ;; *) die "ptemp: PLANTING must be lora, frozen, f3 or r3" ;; esac
    if [ -n "${TAU_SIGMA_MULT:-}" ]; then
      [ -z "$U_PH" ] || die "TAU_SIGMA_MULT sets PH itself; do not pass PH as well"
      MEASURE=${SIGMA_EXPECT_LORA:-any}
      case "$MEASURE" in any|zero|nonzero) ;; *) die "SIGMA_EXPECT_LORA must be any, zero or nonzero" ;; esac
    fi
    case "${QNORM:-}" in "") ;; 1) [ -n "${TAU_SIGMA_MULT:-}" ] || die "QNORM=1 needs TAU_SIGMA_MULT"; QN=1 ;;
                         *) die "QNORM must be 1 or unset" ;; esac ;;
  eurlex57k:pbase)
    KIND=stage2; OPTSET=${U_OPTSET:-v2b}; BHSPEC=$U_BH
    [ -n "$BHSPEC" ] || die "pbase needs BH (the PLANT_BASE_HEAD value)"
    case "$BHSPEC" in planted*) die "for PLANT_BASE_HEAD=planted use ARM=bplanted_ladder or bplanted_flat" ;; esac
    case "$U_SCORER" in "") ;; lora|frozen|f3|r3) PLANTING=$U_SCORER ;; *) die "SCORER must be lora, frozen, f3 or r3" ;; esac ;;
  codiesp:c1|codiesp:r3|codiesp:replant) KIND=cod ;;
  codiesp:base_v2b)    KIND=stage2; OPTSET=v2b; HUBKIND=stage1 ;;
  codiesp:plant_v2b)   KIND=stage5; PLANTING=stored; OPTSET=v2b ;;
  *) die "unknown ARM=$ARM for DATASET=$DATASET (ARM=list shows the arms)" ;;
esac
if [ "$KIND" = plant ]; then
  [ -z "$TAG" ] || die "plantings are shared by name: TAG applies to arms only"
  NAME=$ARM
else
  NAME=$ARM$TAG
fi
LOG=$TREE/logs/$NAME
STAMP=$(date '+%Y%m%d-%H%M%S')

# ------------------------------------------------------------------------------------------------ helpers
qtok() {   # one token for printing: as is when it is plain, else single-quoted
  case "$1" in
    ''|*[!A-Za-z0-9_./:=,@+%-]*) printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")" ;;
    *) printf '%s' "$1" ;;
  esac
}
note() {   # a timestamped line in the arm's timeline (DRYRUN: a comment)
  if [ "$DRYRUN" = 1 ]; then printf '# %s\n' "$*"
  else printf '[%s] %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$*" | tee -a "$LOG/timeline.txt"; fi
}
fail() { note "FAILED: $1"; if [ -n "${2:-}" ] && [ -f "$2" ]; then tail -30 "$2" >&2; fi; exit 1; }
act() {    # a file-system command: run it, or print it under DRYRUN
  if [ "$DRYRUN" = 1 ]; then
    local t; printf '%s' "$(qtok "$1")"; shift
    for t in "$@"; do printf ' %s' "$(qtok "$t")"; done; printf '\n'
  else "$@"; fi
}
need() {   # need PATH MESSAGE: stop unless PATH exists (DRYRUN: say what is missing and go on)
  [ -e "$1" ] && return 0
  if [ "$DRYRUN" = 1 ]; then note "not there yet: $1 ($2)"; return 0; fi
  fail "$2"
}
show() {   # show LABEL LOG ENV... -- CMD ARGS...: print a step as a block that can be pasted into a shell
  local label=$1 logf=$2 t envs=(); shift 2
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  printf '\n# %s\n(cd %s &&' "$label" "$(qtok "$SCRIPTS")"
  if [ ${#envs[@]} -gt 0 ]; then printf ' env'; for t in "${envs[@]}"; do printf ' %s' "$(qtok "$t")"; done; fi
  printf ' %s' "$(qtok "$1")"; shift
  if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then printf ' %s' "$(qtok "$1")"; shift; fi   # an interpreter's script
  while [ $# -gt 0 ]; do   # one option per line; "--flag value" stays together
    t=$1; shift
    if [ "${t#--}" != "$t" ] && [ "${t#*=}" = "$t" ] && [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
      printf ' \\\n    %s %s' "$(qtok "$t")" "$(qtok "$1")"; shift
    else
      printf ' \\\n    %s' "$(qtok "$t")"
    fi
  done
  printf ') > %s 2>&1\n' "$(qtok "$logf")"
}
check_log() {   # the launch wrappers exit 0 even when training fails, so the log decides (as the cluster scripts did)
  if grep -q -E "CUDA out of memory|An error occurred|Traceback \(most recent call last\)" "$1"; then fail "$2: error in $1" "$1"; fi
  if grep -q -E "'(eval_)?loss': (nan|inf)" "$1"; then fail "$2: non-finite loss in $1" "$1"; fi
}
step() {   # step MODE LABEL LOG ENV... -- CMD ARGS...   (run in the scripts directory, output to LOG)
           # MODE wrap: a launch wrapper (the log decides); strict: the exit status decides too; soft: report and go on
  local mode=$1 label=$2 logf=$3 rc=0 envs=(); shift 3
  if [ "$DRYRUN" = 1 ]; then show "$label" "$logf" "$@"; return 0; fi
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  note "$label: start"
  ( cd "$SCRIPTS" && env ${envs[@]+"${envs[@]}"} "$@" ) > "$logf" 2>&1 || rc=$?
  if [ "$mode" = soft ]; then
    if [ "$rc" != 0 ] || grep -q -E "Traceback \(most recent call last\)" "$logf"; then note "$label: FAILED (see $logf); going on"; return 1; fi
  else
    [ "$mode" = wrap ] || [ "$rc" = 0 ] || fail "$label: exit status $rc (see $logf)" "$logf"
    check_log "$logf" "$label"
  fi
  note "$label: done"
}
GL=""
gpu_log_start() {   # GPU memory every 30 s while a stage trains (as the cluster scripts logged it)
  [ "$DRYRUN" = 1 ] && return 0
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  nvidia-smi --query-gpu=index,timestamp,memory.used --format=csv,noheader -l 30 > "$LOG/gpu_mem_$1.csv" 2>/dev/null &
  GL=$!
}
gpu_log_stop() { if [ -n "$GL" ]; then kill "$GL" 2>/dev/null || true; fi; GL=""; }
trap gpu_log_stop EXIT
grep_to_timeline() {   # grep_to_timeline PATTERN LOG: copy matching lines (the switches as the code parsed them) to the timeline
  [ "$DRYRUN" = 1 ] && return 0
  grep -h -E "$1" "$2" 2>/dev/null | head -10 | sed 's/^/  /' | tee -a "$LOG/timeline.txt" || true
}
copy_partition() {   # copy_partition DIR: the shared labels_partition.json into DIR (an existing copy must be identical)
  local dst=$1/labels_partition.json
  if [ "$DRYRUN" = 1 ]; then act cp "$PARTITION" "$dst"; return 0; fi
  [ -s "$PARTITION" ] || fail "no labels partition at $PARTITION: run a baseline arm first (e.g. ARM=base_v2b), or set PARTITION"
  if [ -e "$dst" ] && ! cmp -s "$PARTITION" "$dst"; then fail "$dst differs from $PARTITION"; fi
  cp "$PARTITION" "$dst"
}
publish_partition() {   # after a Stage 2 or 5 run: its labels_partition.json becomes the shared one, or must equal it
  local src=$1/labels_partition.json
  if [ "$DRYRUN" = 1 ]; then note "then: $src becomes $PARTITION if there is none yet (else the two must be identical)"; return 0; fi
  [ -s "$src" ] || fail "the run wrote no $src"
  if [ ! -s "$PARTITION" ]; then
    mkdir -p "$(dirname "$PARTITION")"; cp "$src" "$PARTITION"; note "labels partition published: $PARTITION"
  elif ! cmp -s "$src" "$PARTITION"; then fail "this run's $src differs from $PARTITION (label order)"; fi
}
optset_env() {   # optset_env SET: the optimiser and shared-fix switches, appended to ARM_ENV
  case "$1" in
    asrun) ;;
    v2)  ARM_ENV+=("PLANT_OPT=head_lr=3e-4,eps=1e-8,clip=0,fp32=1" "PLANT_FIX=idcg,logits32,notail") ;;
    v2a) ARM_ENV+=("PLANT_FIX=idcg,logits32,notail") ;;
    v2b) ARM_ENV+=("PLANT_OPT=head_lr=3e-5,eps=1e-8,clip=0,fp32=1" "PLANT_FIX=idcg,logits32,notail") ;;
    *) die "OPTSET must be asrun, v2, v2a or v2b" ;;
  esac
}
mul() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%g", a * b }'; }
expand_sigma() {   # expand_sigma SPEC SIGMA: every value @k in a PLANT_HEAD spec becomes k x sigma ("?": a placeholder)
  local spec=$1 sig=$2 out="" item k v IFS=,
  for item in $spec; do
    k=${item%%=*}; v=${item#*=}
    if [ "$item" != "$k" ] && [ "${v#@}" != "$v" ]; then
      if [ "$sig" = "?" ]; then v="<${v#@} x sigma>"; else v=$(mul "$sig" "${v#@}"); fi
      item=$k=$v
    fi
    out=${out:+$out,}$item
  done
  printf '%s\n' "$out"
}
SIG=""
arm_sigma() {   # arm_sigma S4DIR: sets SIG = SIGMA if given, else the planting's measured sigma_m1.txt (ARM=s4_frozen)
  if [ -n "${SIGMA:-}" ]; then SIG=$SIGMA; note "sigma $SIG (SIGMA)"; return 0; fi
  if [ -s "$1/sigma_m1.txt" ]; then SIG=$(cat "$1/sigma_m1.txt"); note "sigma $SIG (M1, $1/sigma_m1.txt)"; return 0; fi
  if [ "$DRYRUN" = 1 ]; then SIG="?"; note "sigma: SIGMA, else $1/sigma_m1.txt (written by ARM=s4_frozen)"; return 0; fi
  fail "no sigma for $1: run ARM=s4_frozen (it writes sigma_m1.txt) or set SIGMA"
}
PH=""; QSCALE_ENV=""
measure_tau() {   # measure_tau S4DIR EXPECT_LORA PART [QSCALE]: tau = TAU_SIGMA_MULT x sigma (M1 as Stage 5 sees it), and A1's gate
  local s4=$1 expect=$2 part=$3 qs=${4:-} sj=$LOG/sigma.json line mult=${TAU_SIGMA_MULT:-3}
  local args=(--s4 "$s4" --model "$MODEL" --csv "$CSV" --part "$part" --n 256 --expect_lora "$expect" --out "$sj")
  [ -z "$qs" ] || args+=(--qscale_out "$qs")
  act rm -f "$sj" ${qs:+"$qs"}
  step strict "sigma: rd_measure_sigma.py on $s4 (expect_lora $expect)" "$LOG/sigma.log" -- "$PY" rd_measure_sigma.py "${args[@]}"
  if [ "$DRYRUN" = 1 ]; then
    PH="nospec,temp=<$mult x sigma>"
    note "then: PH=\$($PY rd_measure_sigma.py --ph_from_json $sj --mult $mult | cut -d' ' -f3)"
    if [ -n "$qs" ]; then
      note "then A1's gate: $PY rd_measure_sigma.py --qspread_from_qscale $qs prints '<q75/q25> train|skip';"
      note "skip (spread < 1.5): write $LOG/qnorm_skipped and stop here, exit 0; train: PLANT_QSCALE=$qs, PH=\$PH,qnorm"
      PH="$PH,qnorm"; QSCALE_ENV="PLANT_QSCALE=$qs"
    fi
    return 0
  fi
  grep_to_timeline "LoRA check:|sigma median|qscale:" "$LOG/sigma.log"
  if ! line=$(cd "$SCRIPTS" && "$PY" rd_measure_sigma.py --ph_from_json "$sj" --mult "$mult"); then fail "no tau from $sj"; fi
  read -r RD_SIGMA RD_TAU PH <<< "$line"
  case "$PH" in nospec,temp=?*) ;; *) fail "unexpected output of --ph_from_json: '$line'" ;; esac
  note "sigma=$RD_SIGMA tau=$RD_TAU (TAU_SIGMA_MULT=$mult) PH=$PH"
  [ -n "$qs" ] || return 0
  if ! line=$(cd "$SCRIPTS" && "$PY" rd_measure_sigma.py --qspread_from_qscale "$qs"); then fail "no spread from $qs"; fi
  read -r RD_QSPREAD RD_QGATE <<< "$line"
  case "$RD_QGATE" in
    skip) note "qnorm SKIPPED: RD_QSPREAD=$RD_QSPREAD < 1.5 (q75/q25 of sigma_l over the seen labels); no training"
          printf 'RD_QSPREAD=%s < 1.5: A1 would be a near no-op; not trained\n' "$RD_QSPREAD" > "$LOG/qnorm_skipped"
          exit 0 ;;
    train) PH="$PH,qnorm"; QSCALE_ENV="PLANT_QSCALE=$qs"; note "qnorm: RD_QSPREAD=$RD_QSPREAD >= 1.5; PH=$PH" ;;
    *) fail "unexpected output of --qspread_from_qscale: '$line'" ;;
  esac
}
need_padmask() {   # PLANT_FIX=padmask needs the xcube of this repository (core.l2r_mask_padding)
  [ "$DRYRUN" = 1 ] && return 0
  (cd "$SCRIPTS" && "$PY" -c "import xcube.l2r.models.core as c, os; assert hasattr(c, 'l2r_mask_padding'); print('xcube from', os.path.dirname(c.__file__))") \
    >> "$LOG/timeline.txt" 2>&1 || fail "the xcube on PYTHONPATH has no PLANT_FIX=padmask (install this repository: pip install -e .)"
}
print_scorer() {   # print_scorer RUN_DIR...: the dev scoring command for this dataset
  if [ "$DATASET" = eurlex57k ]; then
    local a=() d; for d in "$@"; do a+=("$NAME=$d"); done
    note "dev scoring: (cd $PLANT_REPO/scripts && $PY rd_dev_eval.py --csv $CSV --tools . ${a[*]})"
    note "  by band (D1): the same with rd_dev_eval_bands.py"
  else
    note "dev scoring: (cd $PLANT_REPO/scripts && $PY build_desc_keys.py --csv $CSV --partition $PARTITION --tokenizer $MODEL --codes_dir $XCUBE_HOME/data/codiesp_codes --check_dev $* $CODIESP_RUN/CODIESP/${DS}_classify_${MS}_s$SEED)"
  fi
}

# ------------------------------------------------------------------------------------------------ environment
export PATH="$HOME/.local/bin:$PATH"     # accelerate may live there (as run_codiesp.sh)
if [ -n "${VENV:-}" ]; then
  if [ "$DRYRUN" = 1 ]; then echo "source $(qtok "$VENV/bin/activate")"; else source "$VENV/bin/activate"; fi
fi
unset PLANT_HEAD PLANT_BASE_HEAD PLANT_OPT PLANT_FIX PLANT_SCORER PLANT_PLANTED PLANT_LORA_TRAIN PLANT_QSCALE PLANT_SKIP_TEST \
      PLANT_L2R_FREEZE_LLM PLANT_MIG_OVERRIDE PLANT_L2R_HEAD PLANT_L2R_TRUNK PLANT_EVAL_LEVEL PLANT_DIAG_MIG_SPLITS
export PLANT_SEED=$SEED PLANT_GPU=$GPU XCUBE_HOME
export TOKENIZERS_PARALLELISM=False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled WANDB_DISABLED=true NCCL_IB_DISABLE=1
[ -z "${HF_HOME:-}" ] || export HF_HOME
if [ "$SNAPSHOT" = 1 ]; then CODE=$LOG/code_$STAMP; else CODE=$PLANT_REPO; fi
SCRIPTS=$CODE/scripts
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"     # this repository's xcube (padmask, planted MHA) before any other
SHIM_ENV=("PYTHONPATH=$PYTHONPATH")
if [ "$HF_OFFLINE" = 1 ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  SHIM_ENV=("PYTHONPATH=$OUT_BASE/offline_shim:$PYTHONPATH")   # Stages 3 and 4 only, as the cluster jobs
fi

if [ "$DRYRUN" = 1 ]; then
  echo "# run_arm.sh DRYRUN: DATASET=$DATASET MODEL=$MODEL SEED=$SEED ARM=$ARM${TAG:+ TAG=$TAG} (commands only; nothing runs)"
  echo "unset PLANT_HEAD PLANT_BASE_HEAD PLANT_OPT PLANT_FIX PLANT_SCORER PLANT_PLANTED PLANT_LORA_TRAIN PLANT_QSCALE PLANT_SKIP_TEST PLANT_L2R_FREEZE_LLM PLANT_MIG_OVERRIDE PLANT_L2R_HEAD PLANT_L2R_TRUNK PLANT_EVAL_LEVEL PLANT_DIAG_MIG_SPLITS"
  echo "export PLANT_SEED=$SEED PLANT_GPU=$GPU XCUBE_HOME=$(qtok "$XCUBE_HOME")${HF_HOME:+ HF_HOME=$(qtok "$HF_HOME")}"
  echo "export TOKENIZERS_PARALLELISM=False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled WANDB_DISABLED=true NCCL_IB_DISABLE=1"
  [ "$HF_OFFLINE" = 1 ] && echo "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1"
  echo "export PYTHONPATH=$(qtok "$PYTHONPATH")"
else
  command -v accelerate >/dev/null 2>&1 || die "accelerate is not on PATH (pip install -e . in this repository, then accelerate config default --mixed_precision bf16)"
  [ -s "$CSV" ] || die "no dataset CSV at $CSV (scripts/create_eurlex57k.py or scripts/create_codiesp.py writes it under XCUBE_HOME)"
fi
act mkdir -p "$LOG"
if [ "$SNAPSHOT" = 1 ]; then   # later edits to the repository cannot change a queued or running arm
  act mkdir -p "$CODE"
  act cp -R "$PLANT_REPO/scripts" "$CODE/scripts"
  act cp -R "$PLANT_REPO/xcube" "$CODE/xcube"
fi
if [ "$HF_OFFLINE" = 1 ]; then
  if [ "$DRYRUN" = 1 ]; then
    echo "# write $OUT_BASE/offline_shim/sitecustomize.py: with HF_HUB_OFFLINE=1, HfApi.repo_info returns an empty record"
  else
    mkdir -p "$OUT_BASE/offline_shim"
    cat > "$OUT_BASE/offline_shim/sitecustomize.py" <<'EOF'
"""Written by experiments/redesign/run_arm.sh (HF_OFFLINE=1) and put on PYTHONPATH for Stages 3 and 4 only.
bootl2r.py asks the Hub for the base model's last-modified date, for its log only; offline that call raises.
With HF_HUB_OFFLINE=1, HfApi.repo_info returns an empty record instead. Nothing else is changed."""
import os

if os.environ.get("HF_HUB_OFFLINE") == "1":
    try:
        from types import SimpleNamespace

        import huggingface_hub

        def _offline_repo_info(self, repo_id, *args, **kwargs):
            return SimpleNamespace(id=repo_id, last_modified=None, sha=None)

        huggingface_hub.HfApi.repo_info = _offline_repo_info
    except Exception:  # never block start-up
        pass
EOF
  fi
fi
note "run_arm.sh DATASET=$DATASET MODEL=$MODEL SEED=$SEED ARM=$ARM NAME=$NAME GPU=$GPU OUT_BASE=$OUT_BASE CODE=$CODE"
[ "$EP_CLS" = "$EP_CLS_REC" ] || note "EP_CLS=$EP_CLS (the record used $EP_CLS_REC)"
if [ "$DRYRUN" != 1 ]; then
  (cd "$SCRIPTS" && md5sum multilabel_classify.py learning2rank.py bootl2r.py rd_measure_sigma.py ../xcube/l2r/models/core.py 2>/dev/null \
     || md5 -r multilabel_classify.py learning2rank.py bootl2r.py rd_measure_sigma.py ../xcube/l2r/models/core.py) > "$LOG/code_md5.txt" 2>&1 || true
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader >> "$LOG/timeline.txt" 2>&1 || true
fi

# ------------------------------------------------------------------------------------------------ Stage 2 / Stage 5 arms
classifier() {   # classifier TASK HUB: one Stage 2 or Stage 5 run in this arm's own base dir, ARM_ENV as its switches
  local task=$1 hub=$2 base=$TREE/arm_$NAME out=${DS}_rd_${NAME}_${MS}_s$SEED d stage=5
  d=$base/$ROOT
  [ "$task" = multilabel-classify ] && stage=2
  act mkdir -p "$d"
  if [ "$DRYRUN" = 1 ] || [ -s "$PARTITION" ]; then copy_partition "$d"
  elif [ "$stage" = 5 ]; then fail "no labels partition at $PARTITION: run a baseline arm first, or set PARTITION"
  else note "no shared labels partition yet: this run writes it and it becomes $PARTITION"; fi
  act rm -rf "${d:?}/$out"
  gpu_log_start train
  step wrap "Stage $stage: $NAME" "$LOG/train.log" ${ARM_ENV[@]+"${ARM_ENV[@]}"} -- \
    launches/launchmultilabelclas --source_url="$SRC" --data="$DATA" --max_length=512 \
      --base_dir="$base" --output_dir="$out" --hub_model_id="$hub" --model_name="$MODEL" \
      --task="$task" --do_fresh_training --num_train_epochs="$EP_CLS" \
      --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
      --learning_rate=3e-5 --final_lr_scheduling=1e-6 --warmup_steps=5 \
      --metric_for_best_model=r_precision --rare_threshold=8 --label_coverage_frac=1.0 --skip_push_to_hub
  gpu_log_stop
  if [ "$DRYRUN" != 1 ]; then
    [ -e "$d/$out/preds_dev_logits.npy" ] || fail "no dev predictions in $d/$out"
    [ ! -e "$d/$out/preds_test_logits.npy" ] || fail "test predictions written although PLANT_SKIP_TEST=1"
    grep_to_timeline "^\[head variant\]|^\[optimizer variant\]|^\[fix variant\]|^\[lora train\]|PLANT_SKIP_TEST" "$LOG/train.log"
  fi
  publish_partition "$d"
  note "done: $d/$out"
  print_scorer "$d/$out"
}

run_stage2() {
  local hub=$MODEL
  ARM_ENV=("PLANT_SKIP_TEST=1")
  optset_env "$OPTSET"
  case "$HUBKIND" in
    model) ;;
    ground) planting_dir "$PLANTING"; need "$S4D/ground_model" "no LoRA trunk at $S4D/ground_model: run ARM=s4_$PLANTING first"
            hub=$S4D/ground_model ;;
    stage1) need "$STAGE1_DIR/adapter_config.json" "no Stage 1 adapter at $STAGE1_DIR (set CODIESP_RUN or STAGE1_DIR)"
            hub=$STAGE1_DIR ;;
  esac
  [ -z "$BHSPEC" ] || ARM_ENV+=("PLANT_BASE_HEAD=$BHSPEC")
  if [ "$PLANTED" = 1 ]; then
    planting_dir "$PLANTING"; need "$S4D/planted_head.pt" "no $S4D/planted_head.pt: run ARM=s4_mha first"
    ARM_ENV+=("PLANT_PLANTED=$S4D/planted_head.pt")
  fi
  if [ "$ARM" = pbase ] && [ -n "$PLANTING" ]; then
    planting_dir "$PLANTING"; need "$S4D/pytorch_model.bin" "no Stage 4 output at $S4D: run ARM=s4_$PLANTING first"
    ARM_ENV+=("PLANT_SCORER=$S4D")
  fi
  classifier multilabel-classify "$hub"
}

run_stage5() {
  local head=$HEADSPEC qs=""
  planting_dir "$PLANTING"
  if [ "$PLANTING" = stored ]; then
    need "$S4D/pytorch_model.bin" "no stored Stage 4 output at $S4D (set CODIESP_RUN or S4DIR)"
  else
    need "$S4D/pytorch_model.bin" "no Stage 4 output at $S4D: run ARM=s4_$PLANTING first, or set S4DIR"
  fi
  ARM_ENV=("PLANT_SKIP_TEST=1")
  optset_env "$OPTSET"
  if [ -n "$MEASURE" ]; then   # tau = 3 sigma of this planting, measured as Stage 5 will see it
    [ "$QN" = 1 ] && qs=$LOG/qscale.pt
    measure_tau "$S4D" "$MEASURE" "$PARTITION" "$qs"
    head=$PH
    [ -z "$QSCALE_ENV" ] || ARM_ENV+=("$QSCALE_ENV")
  else
    case "$head" in *@*) arm_sigma "$S4D"; head=$(expand_sigma "$head" "$SIG") ;; esac
  fi
  [ -z "$head" ] || ARM_ENV+=("PLANT_HEAD=$head")
  classifier multilabel-plantclassify "$S4D"
}

# ------------------------------------------------------------------------------------------------ EURLEX57K planting steps
run_plant_step() {
  local s4 ep envs=() d
  act mkdir -p "$PLANTD"
  copy_partition "$PLANTD"
  if [ "$STEP" = s3 ]; then
    act rm -rf "${PLANTD:?}/$S3"   # never reuse a partial Stage 3 cache
    step wrap "Stage 3 (MIG from the training documents, one pass)" "$LOG/stage3.log" "${SHIM_ENV[@]}" -- \
      launches/launch_l2rboot --source_url="$SRC" --data="$DATA" --base_dir="$TREE/plant" --output_dir="$S3" \
        --hub_model_id="$MODEL" --bs=8 --chnk_sz=200 --max_length=512
    need "$PLANTD/$S3" "Stage 3 wrote no $PLANTD/$S3"
    note "done: $PLANTD/$S3"
    return 0
  fi
  need "$PLANTD/$S3" "no Stage 3 output at $PLANTD/$S3: run ARM=s3 first"
  s4=$(s4name "$STEP"); d=$PLANTD/$s4
  case "$STEP" in
    lora)   ep=${EP_L2R:-6} ;;
    frozen) ep=${EP_L2R:-2}; envs=("PLANT_L2R_FREEZE_LLM=1" "PLANT_FIX=idcg") ;;
    f3)     ep=${EP_L2R:-2}; envs=("PLANT_L2R_FREEZE_LLM=1" "PLANT_FIX=idcg,notail,padmask"); need_padmask ;;
    r3)     ep=${EP_L2R:-2}; envs=("PLANT_FIX=idcg,notail,padmask"); need_padmask ;;
    mha)    ep=${EP_L2R:-3}; envs=("PLANT_L2R_FREEZE_LLM=1" "PLANT_FIX=idcg,notail" "PLANT_L2R_HEAD=${L2RH:-mha,dropunseen}") ;;
  esac
  act rm -rf "${d:?}"
  gpu_log_start stage4
  step wrap "Stage 4 ($STEP planting, $ep epochs)" "$LOG/stage4.log" ${envs[@]+"${envs[@]}"} "${SHIM_ENV[@]}" -- \
    launches/launch_l2r_training --source_url="$SRC" --data="$DATA" --data_l2r_fname_prefix="$DS" --max_length=512 \
      --base_dir="$TREE/plant" --l2r_boot_dir="$S3" --output_dir="$s4" \
      --hub_model_id="$MODEL" --model_name="$MODEL" \
      --do_fresh_training --num_train_epochs="$ep" --learning_rate=1e-4 --warmup_steps=0 \
      --metric_for_best_model=ndcg@25 \
      --per_device_train_batch_size=2 --per_device_eval_batch_size=2 --gradient_accumulation_steps=4 --skip_push_to_hub
  gpu_log_stop
  if [ "$DRYRUN" != 1 ]; then
    local f; for f in pytorch_model.bin config.json lookup_table.pt; do [ -e "$d/$f" ] || fail "Stage 4 output incomplete: no $d/$f"; done
    case "$STEP" in
      frozen|f3|mha) grep -q "^\[l2r frozen LLM\]" "$LOG/stage4.log" || fail "the LLM was not frozen" ;;
      lora|r3) ! grep -q "l2r frozen LLM" "$LOG/stage4.log" || fail "the LLM was frozen ($STEP trains the LoRA)" ;;
    esac
    case "$STEP" in
      f3|r3) grep -q "^\[l2r fix\] PLANT_FIX notail" "$LOG/stage4.log" || fail "notail was not applied"
             grep -q "^\[l2r fix\] PLANT_FIX padmask" "$LOG/stage4.log" || fail "padmask was not applied"
             [ -e "$d/ground_model" ] || fail "Stage 4 output incomplete: no $d/ground_model" ;;
      mha)   [ -e "$d/planted_head.pt" ] || fail "no $d/planted_head.pt" ;;
    esac
    grep_to_timeline "^\[l2r head\]|^\[l2r fix\]|^\[l2r frozen LLM\]" "$LOG/stage4.log"
    note "dev nDCG@25 by evaluation: $(grep -o "'eval_ndcg@25': [0-9.e-]*" "$LOG/stage4.log" | awk '{printf "%s ", $2}')"
  fi
  case "$STEP" in   # M1-M3 on the planted queries (measure_frozen_mb.py: the frozen LLM, LoRA B = 0)
    frozen|f3)
      local mode=strict; [ "$STEP" = f3 ] && mode=soft
      act rm -f "$d/sigma_m1.txt"
      if step "$mode" "M1-M3 on $s4 (measure_frozen_mb.py)" "$LOG/measure.log" -- \
           "$PY" measure_frozen_mb.py --model "$MODEL" --s4 "$d" --part "$PLANTD/labels_partition.json" \
             --csv "$CSV" --n 256 --out "$LOG/measure.json"; then
        if [ "$DRYRUN" = 1 ]; then
          note "then: its \"sigma\" (rounded to 0.5) -> $d/sigma_m1.txt (the W1 arms read it)"
        else
          "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["sigma"])' "$LOG/measure.json" > "$d/sigma_m1.txt" \
            || fail "no sigma in $LOG/measure.json"
          note "sigma (M1) $(cat "$d/sigma_m1.txt") -> $d/sigma_m1.txt"
        fi
      fi ;;
  esac
  note "done: $d"
}

# ------------------------------------------------------------------------------------------------ CodiEsp arms
run_cod() {
  local base=$TREE/arm_$NAME d s4 s5 s5b ok
  d=$base/$ROOT
  need "$STAGE1_DIR/adapter_config.json" "no Stage 1 adapter at $STAGE1_DIR (set CODIESP_RUN or STAGE1_DIR)"
  [ "$ARM" = r3 ] && need_padmask
  act mkdir -p "$d"
  copy_partition "$d"
  case "$ARM" in
    c1)      s4=${DS}_l2rtrain_c1_${MS}_s$SEED;     s5=${DS}_plantclassify_c1_${MS}_s$SEED ;;
    r3)      s4=${DS}_l2rtrain_r3_${MS}_s$SEED;     s5=${DS}_plantclassify_r3a_${MS}_s$SEED; s5b=${DS}_plantclassify_r3b_${MS}_s$SEED ;;
    replant) s4=${DS}_l2rtrain_frozen_${MS}_s$SEED; s5=${DS}_plantclassify_rp_${MS}_s$SEED ;;
  esac
  # Stage 3, as run_codiesp.sh (MIG=neighbours): a pass on the training notes, the neighbour table, a second pass
  act rm -rf "${d:?}/$S3" "${d:?}/${S3}_nb" "${d:?}/mig_neighbours"
  step wrap "Stage 3, first pass" "$LOG/stage3a.log" "${SHIM_ENV[@]}" -- \
    launches/launch_l2rboot --source_url="$SRC" --data="$DATA" --base_dir="$base" --output_dir="$S3" \
      --hub_model_id="$MODEL" --bs=8 --chnk_sz=200 --max_length=2048
  step strict "neighbour MIG (build_mig_override.py)" "$LOG/mig_override.log" -- \
    "$PY" build_mig_override.py --info "$d/$S3/${DS}_tok_lbl_info.pkl" --tokenizer "$MODEL" \
      --csv "$CSV" --partition "$d/labels_partition.json" --outdir "$d/mig_neighbours"
  step wrap "Stage 3, second pass (neighbour MIG)" "$LOG/stage3b.log" "PLANT_MIG_OVERRIDE=$d/mig_neighbours/union_p2+smooth1.pt" "${SHIM_ENV[@]}" -- \
    launches/launch_l2rboot --source_url="$SRC" --data="$DATA" --base_dir="$base" --output_dir="${S3}_nb" \
      --hub_model_id="$MODEL" --bs=8 --chnk_sz=200 --max_length=2048
  # Stage 4 (6 epochs, as run_codiesp.sh), with the arm's planting switches
  local envs=()
  case "$ARM" in
    c1)      envs=("PLANT_L2R_FREEZE_LLM=1" "PLANT_FIX=${S4FIX:-idcg}" "PLANT_L2R_TRUNK=$STAGE1_DIR") ;;
    r3)      envs=("PLANT_FIX=idcg,notail,padmask") ;;
    replant) envs=("PLANT_L2R_FREEZE_LLM=1" "PLANT_FIX=idcg") ;;
  esac
  act rm -rf "${d:?}/$s4"
  gpu_log_start stage4
  step wrap "Stage 4 ($ARM planting)" "$LOG/stage4.log" "${envs[@]}" "${SHIM_ENV[@]}" -- \
    launches/launch_l2r_training --source_url="$SRC" --data="$DATA" --data_l2r_fname_prefix="$DS" --max_length=512 \
      --base_dir="$base" --l2r_boot_dir="${S3}_nb" --output_dir="$s4" \
      --hub_model_id="$MODEL" --model_name="$MODEL" \
      --do_fresh_training --num_train_epochs="${EP_L2R:-6}" --learning_rate=1e-4 --warmup_steps=0 \
      --metric_for_best_model=ndcg@25 \
      --per_device_train_batch_size=2 --per_device_eval_batch_size=2 --gradient_accumulation_steps=4 --skip_push_to_hub
  gpu_log_stop
  if [ "$DRYRUN" != 1 ]; then
    local f; for f in pytorch_model.bin config.json lookup_table.pt; do [ -e "$d/$s4/$f" ] || fail "Stage 4 output incomplete: no $d/$s4/$f"; done
    case "$ARM" in
      c1) grep -q "^\[l2r trunk\] PLANT_L2R_TRUNK=" "$LOG/stage4.log" || fail "Stage 4 did not load the Stage 1 trunk" ;;
      r3) grep -q "^\[l2r fix\] PLANT_FIX notail" "$LOG/stage4.log" || fail "notail was not applied"
          grep -q "^\[l2r fix\] PLANT_FIX padmask" "$LOG/stage4.log" || fail "padmask was not applied"
          ! grep -q "l2r frozen LLM" "$LOG/stage4.log" || fail "Stage 4 froze the LLM (R3 trains the LoRA)" ;;
      replant) grep -q "l2r frozen LLM" "$LOG/stage4.log" || fail "the LLM was not frozen" ;;
    esac
    grep_to_timeline "^\[l2r trunk\]|^\[l2r fix\]|^\[l2r frozen LLM\]" "$LOG/stage4.log"
    note "dev nDCG@25 by evaluation: $(grep -o "'eval_ndcg@25': [0-9.e-]*" "$LOG/stage4.log" | awk '{printf "%s ", $2}')"
  fi
  # Stage 5 (20 epochs, as run_codiesp.sh), from that Stage 4 output
  cod_stage5() {   # cod_stage5 OUT LOGNAME ENV...
    local out=$1 ln=$2; shift 2
    act rm -rf "${d:?}/$out"
    gpu_log_start "$ln"
    step wrap "Stage 5 ($ln)" "$LOG/$ln.log" "$@" -- \
      launches/launchmultilabelclas --source_url="$SRC" --data="$DATA" --max_length=512 \
        --base_dir="$base" --output_dir="$out" --hub_model_id="$d/$s4" --model_name="$MODEL" \
        --task=multilabel-plantclassify --do_fresh_training --num_train_epochs="$EP_CLS" \
        --per_device_train_batch_size=8 --per_device_eval_batch_size=8 \
        --learning_rate=3e-5 --final_lr_scheduling=1e-6 --warmup_steps=5 \
        --metric_for_best_model=r_precision --rare_threshold=8 --label_coverage_frac=1.0 --skip_push_to_hub
    gpu_log_stop
    [ "$DRYRUN" = 1 ] && return 0
    [ -e "$d/$out/preds_dev_logits.npy" ] || fail "$ln: no dev predictions"
    grep_to_timeline "^\[head variant\]|^\[lora train\]|^\[optimizer variant\]|^\[fix variant\]|PLANT_SKIP_TEST" "$LOG/$ln.log"
  }
  local v2b=("PLANT_OPT=head_lr=3e-5,eps=1e-8,clip=0,fp32=1" "PLANT_FIX=idcg,logits32,notail" "PLANT_SKIP_TEST=1")
  case "$ARM" in
    c1)
      cod_stage5 "$s5" stage5 "PLANT_LORA_TRAIN=q,v" "${v2b[@]}"
      [ "$DRYRUN" = 1 ] || [ ! -e "$d/$s5/preds_test_logits.npy" ] || fail "test predictions written although PLANT_SKIP_TEST=1"
      print_scorer "$d/$s5" ;;
    r3)
      cod_stage5 "$s5" stage5a "${v2b[@]}"                       # (a) the as-run head: PLANT_HEAD unset
      if [ "$DRYRUN" != 1 ]; then
        ! grep -q "^\[head variant\] PLANT_HEAD=" "$LOG/stage5a.log" || fail "stage5a ran with a PLANT_HEAD (it must be the head as run)"
        [ ! -e "$d/$s5/preds_test_logits.npy" ] || fail "test predictions written although PLANT_SKIP_TEST=1"
      fi
      measure_tau "$d/$s4" nonzero "$d/labels_partition.json"    # (b) W1-D's head at TAU_SIGMA_MULT (3) x sigma, LoRA applied
      cod_stage5 "$s5b" stage5b "${v2b[@]}" "PLANT_HEAD=$PH"
      if [ "$DRYRUN" != 1 ]; then
        grep -q "^\[head variant\] PLANT_HEAD='$PH'" "$LOG/stage5b.log" || fail "stage5b did not run with PLANT_HEAD=$PH"
        [ ! -e "$d/$s5b/preds_test_logits.npy" ] || fail "test predictions written although PLANT_SKIP_TEST=1"
      fi
      print_scorer "$d/$s5" "$d/$s5b" ;;
    replant)
      cod_stage5 "$s5" stage5                                    # exactly run_codiesp.sh's Stage 5: no PLANT_* switch
      if [ "$DRYRUN" != 1 ]; then [ -e "$d/$s5/preds_test_logits.npy" ] || fail "Stage 5 test predictions missing"; fi
      note "the pre-registration scored dev first and kept the test predictions unread (docs/preregistrations/codiesp-replanting-2026-11-29/)"
      print_scorer "$d/$s5" ;;
  esac
  note "done: $d"
}

# ------------------------------------------------------------------------------------------------ run
case "$KIND" in
  plant)  run_plant_step ;;
  stage2) run_stage2 ;;
  stage5) run_stage5 ;;
  cod)    run_cod ;;
esac
exit 0
