#!/bin/bash
# Only after DECISION.json says REPLACE: assemble run dirs (stored baseline + re-planted PLANT), apply D post hoc with the
# dev-chosen gammas (baseline: 0.5 Mistral, 1 Llama, as stored), score test with the unchanged eval_codiesp_rq6.py, with
# and without D.
set -e; source $WORK/replant/common.sh; cd $RP
grep -q '"decision": "REPLACE"' DECISION.json || { echo "DECISION is not REPLACE: no test scoring"; exit 0; }
GM=$(python3 -c "import json; print(json.load(open('DECISION.json'))['mistral']['replant_gamma'])")
GL=$(python3 -c "import json; print(json.load(open('DECISION.json'))['llama']['replant_gamma'])")
echo "gamma re-planted: mistral $GM llama $GL"
RM=(); RL=()
for k in 1 2 3 4 5 6 7; do B=$RP/runs/mistral7b_s$k/CODIESP; mkdir -p $B; cp $PART $B/
  ln -sfn $(ls -d $A/CODIESP-SEEDS-2026-11-22/h100-*/box/plant/tmp_codiesp_s$k/CODIESP/codiesp_icd10_classify_mistral7b_s$k) $B/codiesp_icd10_classify_mistral7b_s$k
  ln -sfn $RP/pulled/mistral7b_s$k/codiesp_icd10_plantclassify_rp_mistral7b_s$k $B/codiesp_icd10_plantclassify_rp_mistral7b_s$k
  RM+=(--run mistral7b_s$k $RP/runs/mistral7b_s$k); done
for k in 1 2 3 4 5; do B=$RP/runs/llama8b_s$k/CODIESP; mkdir -p $B; cp $PART $B/
  ln -sfn $(ls -d $A/RQ6-CODIESP-2026-11-25/box-*/box/plant/tmp_codiesp_llama_s$k/CODIESP/codiesp_icd10_classify_llama8b_s$k) $B/codiesp_icd10_classify_llama8b_s$k
  ln -sfn $RP/pulled/llama8b_s$k/codiesp_icd10_plantclassify_rp_llama8b_s$k $B/codiesp_icd10_plantclassify_rp_llama8b_s$k
  RL+=(--run llama8b_s$k $RP/runs/llama8b_s$k); done
cd $RP/tools
$UV posthoc_runs.py --csv $CSV --tokenizer $TM --codes_dir $CODES --out $RP/posthoc/mistral --gamma_plant $GM --gamma_base 0.5 --kappa 1 "${RM[@]}" > $RP/posthoc_mistral.log 2>&1
$UV posthoc_runs.py --csv $CSV --tokenizer $TL --codes_dir $CODES --out $RP/posthoc/llama --gamma_plant $GL --gamma_base 1 --kappa 1 "${RL[@]}" > $RP/posthoc_llama.log 2>&1
TFA=(--tf mistral7b $TF/scores_Mistral-7B-Instruct-v0-3_zero.npz $TF/scores_Mistral-7B-Instruct-v0-3_few.npz --tf llama8b $TF/scores_Llama-3-1-8B-Instruct_zero.npz $TF/scores_Llama-3-1-8B-Instruct_few.npz)
$UV eval_codiesp_rq6.py --runs mistral7b $(for k in 1 2 3 4 5 6 7; do echo $RP/posthoc/mistral/mistral7b_s$k; done) --runs llama8b $(for k in 1 2 3 4 5; do echo $RP/posthoc/llama/llama8b_s$k; done) "${TFA[@]}" --csv $CSV --out $RP/results/rq6_replant_d > $RP/eval_d.log 2>&1 &
$UV eval_codiesp_rq6.py --runs mistral7b $(for k in 1 2 3 4 5 6 7; do echo $RP/runs/mistral7b_s$k; done) --runs llama8b $(for k in 1 2 3 4 5; do echo $RP/runs/llama8b_s$k; done) "${TFA[@]}" --csv $CSV --out $RP/results/rq6_replant_nod > $RP/eval_nod.log 2>&1 &
wait; ls $RP/results/rq6_replant_d $RP/results/rq6_replant_nod; echo TEST_EVAL_DONE
