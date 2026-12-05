# Design paths

A **design path** is one way of building or changing PLANT that exists in this repository as code, can be switched
on by an environment variable or a script, and was tested (or deliberately left untested) under a rule written down
before its data were read. The paper's PLANT is the default path. The other paths were built after the paper:
description evidence for rare codes on CodiEsp (2026-11-22 to 11-27), and the redesign of 2026-11-28 to 11-30, which
asked why PLANT trails its own baseline on EURLEX57K and what to change.

Every switch is off by default. With no `PLANT_*` variable set, the scripts run the default pipeline unchanged; the
tests in `tests/` check this for each switch.

Each document below gives the idea, the switches and scripts that implement it, the commands, the status, the
results with their split, seeds and source, and the known caveats. The redesign's arms run through one portable
runner, [`experiments/redesign/run_arm.sh`](../../experiments/redesign/README.md).

## How to read the numbers

- **Metric.** Note-level R-precision x 100: a document's labels ranked once, each label's score its maximum over the
  document's 512-token chunks. On EURLEX57K the redesign scores each document's first chunk only (see
  [diagnostics.md](diagnostics.md), `rd_dev_eval.py`), with ties broken at random in expectation.
- **Bands** count training documents (CodiEsp: training notes): never seen (0), seen 1-7, seen 8+, all. D1 splits 8+
  into 8-49, 50-199, 200+.
- **Split.** Every number says dev or test. The redesign arms ran with `PLANT_SKIP_TEST=1` and are **dev only**. A
  confirmatory test of a redesigned system on test data has **not** been run, so no redesigned system has a test
  number. Test numbers exist only for the stored systems: the paper's PLANT, the baseline, PLANT-D in its
  inference-time form, the description fusion, the MIG-prior pilot and the training-free pipeline.
- **Seeds** are given with every number. One-seed dev differences of about 0.6 can come from the hardware alone (a
  rerun on a different GPU moved all-codes dev by 0.6; store README PLANT-D-2026-11-26).
- **Sources.** Public files of this repository (`results/`, `docs/preregistrations/`, `README.md`); a store README,
  named by its run id (for example CODIESP-SEEDS-2026-11-22), which is the run store's record of that run and is not
  part of this repository; or "the redesign record", the author's notebook of the 2026-11-28 to 11-30 redesign, also
  not part of this repository.
- **Names.** "baseline" is Stage 2 (random label queries, 8-head attention). "base_v2b" and "plant_f_v2b" are the
  redesign's baseline and PLANT reference with the shared optimiser setting v2b and fixes
  ([optimizer-and-fixes.md](optimizer-and-fixes.md)).

## Index

| Path | Idea in one line | Switch(es) | Data / backbones tried | Status | Best evidence (split, seeds, number) | Doc |
|---|---|---|---|---|---|---|
| PLANT (the paper) | plant each label's attention by learning to rank tokens by MIG, then fine-tune | none (`run_codiesp.sh`, `run_eurlex57k.sh`) | CodiEsp: Mistral-7B, Llama-3.1-8B; EURLEX57K: Qwen3-8B | default | CodiEsp test, Mistral, 7 seeds: PLANT - baseline +4.2 [+3.0, +5.3], 7 of 7. EURLEX57K test, Qwen, 3 seeds, 9 epochs, first chunk: -9.6 [-10.3, -8.9] | [plant.md](plant.md) |
| Neighbour MIG | codes with few or no training notes take MIG from their ICD-prefix neighbours | `MIG=neighbours` (default), `build_mig_override.py` | CodiEsp: Mistral, Llama | default (CodiEsp) | single runs: dev 19.0 against 16.1 for `MIG=train` | [plant.md](plant.md) |
| MIG description prior | shrink each code's MIG toward its description's tokens | `MIG=prior`, `PRIOR_M`, `PRIOR_RARE_BELOW`, `build_mig_prior.py` | CodiEsp: Mistral | negative | arm B - neighbour MIG, 2 seeds: dev -3.5 [-4.4, -2.6], test -3.1 [-4.1, -2.0] | [mig-prior.md](mig-prior.md) |
| Description fusion | add a description-match score to the final scores, with five weights and offsets chosen on dev | `fuse_desc.py` (CPU) | CodiEsp: Mistral | not adopted (met its criterion; RQ6 was rerun with PLANT-D instead) | test, 7 seeds: fused - PLANT, all codes +5.9 [+4.9, +6.9], 7 of 7 | [desc-fusion.md](desc-fusion.md) |
| PLANT-D, inference-time | one fixed rule mixes PLANT's logits with description evidence, weighted by training count | `posthoc_runs.py`, `posthoc_eurlex.py` | CodiEsp: Mistral, Llama; EURLEX57K: Qwen | adopted (the reported PLANT-D) | CodiEsp test, Mistral, 7 seeds: PLANT-D - PLANT +4.4 [+3.3, +5.6], 7 of 7 | [plant-d.md](plant-d.md) |
| PLANT-D, trained head | the same rule inside Stage 5 during training | `DESC=exact` (`run_codiesp.sh`), `--desc_*` | CodiEsp: Mistral | negative | dev, 2 seeds: trained - untrained head, all codes -7.7 on each seed | [plant-d.md](plant-d.md) |
| PLANT-D, contextual match | soft match of note and description hidden states | `DESC=ctx` | synthetic data; one forward-only probe | untested | dev probe, 1 seed: ties the exact match at layer 8 (29.9 against 29.8) | [plant-d.md](plant-d.md) |
| Optimiser v2b + shared fixes | let per-label tensors move (eps, fp32, no clipping); fix the normaliser, bf16 readout, tail chunks | `PLANT_OPT`, `PLANT_FIX=idcg,logits32,notail` | EURLEX57K: Qwen, Llama, Mistral; CodiEsp: Mistral | adopted (both arms of every redesign comparison) | EURLEX57K dev, 1 seed: base_v2b 66.0 against 65.3 as run; fixes alone lift PLANT 54.1 to 56.6 | [optimizer-and-fixes.md](optimizer-and-fixes.md) |
| Optimiser v2 | per-label tensors at a 10x learning rate | `PLANT_OPT=head_lr=3e-4,...` | EURLEX57K: Qwen | negative | dev, 1 seed: baseline stuck at the frequency level (8.9 after epoch 2); PLANT 49.5 | [optimizer-and-fixes.md](optimizer-and-fixes.md) |
| Frozen planting | plant only the label queries, on the frozen LLM | `PLANT_L2R_FREEZE_LLM=1` | EURLEX57K: Qwen, Llama, Mistral; CodiEsp: Mistral, Llama | adopted on EURLEX57K (as F3); negative on CodiEsp | EURLEX57K dev, seed 1: 63.0 against 56.6 for PLANT on the LoRA-trained planting (v2b against v2a); 3 seeds: 62.1. CodiEsp dev, Mistral, 7 seeds (pre-registered), with D: 22.9 against 30.8 | [frozen-planting.md](frozen-planting.md) |
| F3 | frozen planting with padding masked and tail chunks dropped in Stage 4 | `PLANT_FIX=idcg,notail,padmask` + `PLANT_L2R_FREEZE_LLM=1` | EURLEX57K: Qwen | adopted (by its hygiene clause) | dev, 1 seed: 65.6 with W1-D's head (W1-D 65.2, base_v2b 66.0) | [frozen-planting.md](frozen-planting.md) |
| W1-D | soft planted attention: one head at temperature 3 sigma, padding and special tokens out | `PLANT_HEAD=nospec,temp=<3 sigma>` | EURLEX57K: Qwen, Llama, Mistral; CodiEsp: Mistral (R3 planting) | adopted (EURLEX57K head) | EURLEX57K dev, 3 seeds: W1-D - base_v2b Qwen -0.63, Llama +0.23, Mistral +2.43 | [heads.md](heads.md) |
| Other wave-1 heads | ladder of temperatures, value/output projections, tau = sigma, tau = 1 | `PLANT_HEAD=ladder,tau0=...`, `vo`, `nospec,temp=...` | EURLEX57K: Qwen | not adopted | dev, 1 seed: 60.7 / 61.5 / 63.7 / 61.9 (W1-D 65.2) | [heads.md](heads.md) |
| Temperature screen, temp8p | tau 2 or 4 sigma; a temperature per training band | `PLANT_HEAD=nospec,temp=...[,temp8p=...]` | EURLEX57K: Qwen | not adopted | dev: tau 3.0 65.4, tau 6.0 64.6 (1 seed); temp8p - W1-D -2.87 (3 seeds) | [heads.md](heads.md) |
| A1 (qnorm) | rescale each planted query to an equal score spread | `PLANT_HEAD=...,qnorm`, `PLANT_QSCALE` | EURLEX57K: Qwen | untested (stopped at its gate) | spread q75/q25 1.09 and 1.11 on the two plantings, below the 1.5 gate | [heads.md](heads.md) |
| PLANT + 8-head branch | add a zero-initialised baseline-style branch to PLANT | `PLANT_HEAD=mha` | EURLEX57K: Qwen | not adopted | dev, 1 seed: 62.1 with v2 (base_v2b 66.0) | [heads.md](heads.md) |
| PLANT-B | the baseline's 8 heads with the planted scores as an attention bias | `PLANT_HEAD=bias`, `PLANT_BASE_HEAD=bias` | EURLEX57K: Qwen | not adopted | dev, 1 seed: 54.6 (shared trunk) | [heads.md](heads.md) |
| Planted MHA | plant the baseline's exact 8-head attention, then train it as the baseline | `PLANT_L2R_HEAD=mha`, `PLANT_BASE_HEAD=planted,pscale=...` | EURLEX57K: Qwen | negative | dev, 1 seed: 48.3 (ladder), 42.6 (flat) | [planted-mha.md](planted-mha.md) |
| Rule R1 (C1) | plant on, and fine-tune from, the baseline's own Stage 1 trunk | `PLANT_L2R_TRUNK`, `PLANT_LORA_TRAIN=q,v` | CodiEsp: Mistral | negative | dev, 3 seeds: 19.0 against baseline 21.0 and stored PLANT 24.2 | [trunk-r1.md](trunk-r1.md) |
| R3 | LoRA-training planting with padding masked and tail chunks dropped | `PLANT_FIX=idcg,notail,padmask` | EURLEX57K: Qwen; CodiEsp: Mistral | not adopted | EURLEX57K dev, 1 seed: 61.2 (rule needs 64.7); CodiEsp dev, 3 seeds: 23.4 (stored PLANT 24.2) | [r3.md](r3.md) |
| Backbones | the same W1-D recipe on three 7-8B LLMs | `MODEL=...` | EURLEX57K: Qwen, Llama, Mistral | descriptive | dev, 3 seeds each: see W1-D row | [backbones.md](backbones.md) |
| DeepSeek-V3 port | run the five stages with a 671B mixture-of-experts LLM over 8 GPUs | `run_codiesp_deepseek.sh`, `PLANT_MAX_MEMORY_GIB` | CodiEsp (toy model and a smoke test) | untested at full scale | no result; plumbing tested on a toy model | [deepseek-v3.md](deepseek-v3.md) |
| Large label spaces | score a bounded candidate set per document (clusters, a router, factorised label queries) | `--label_space=cluster`, `--candidate_budget`, `--label_embed_rank`, `build_label_clusters.py`, `aggregate_cluster_mig.py` | Amazon-3M (a 600-document, 150-label sample) | untested at full scale (sample smoke test only) | none at full scale | [large-label-spaces.md](large-label-spaces.md) |

Diagnostics (tools, no status): the band split D1, the query-scale check D3, the measurements M1-M3, the bf16 tie
check, the PLANT-D stall check, the pooling check and the attention probes: [diagnostics.md](diagnostics.md).

## Where things stand (2026-11-30)

- On EURLEX57K the redesign's design is F3's frozen planting with W1-D's head at tau = 3 sigma, the v2b optimiser and
  the shared fixes, in both arms. On Qwen3-8B no dev arm beat base_v2b on the three-seed mean; W1-D is -0.63 (redesign
  record).
- On CodiEsp the LoRA trained by planting carries PLANT's lead ([trunk-r1.md](trunk-r1.md), [r3.md](r3.md)), and the
  frozen planting loses ([frozen-planting.md](frozen-planting.md)). No single trunk and head serve both datasets; a
  rule by data size is the open candidate, for the author to decide (redesign record).
- A control that checks whether the label signal at tau = 3 sigma comes from planting (W1-D's head with random codes
  at the same scale) has not been run ([heads.md](heads.md)).
- The confirmatory test on test data has not been run.
