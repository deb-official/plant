#!/bin/bash
# Dev check of the 12 re-planted runs, then the pre-registered decision (reads preds_dev only).
set -e; source $WORK/replant/common.sh; cd $RP/tools
M=$(ls -d $RP/pulled/mistral7b_s*/codiesp_icd10_plantclassify_rp_mistral7b_s* | tr '\n' ' ')
L=$(ls -d $RP/pulled/llama8b_s*/codiesp_icd10_plantclassify_rp_llama8b_s* | tr '\n' ' ')
echo "mistral runs: $(echo $M | wc -w)  llama runs: $(echo $L | wc -w)"
$UV build_desc_keys.py --csv $CSV --partition $PART --tokenizer $TM --codes_dir $CODES --check_dev $M > $RP/dev/new_mistral.txt 2>&1
$UV build_desc_keys.py --csv $CSV --partition $PART --tokenizer $TL --codes_dir $CODES --check_dev $L > $RP/dev/new_llama.txt 2>&1
cd $RP && python3 decide.py && md5sum DECISION.json
