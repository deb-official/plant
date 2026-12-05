# Reproducing PLANT on CodiEsp (public data)

CodiEsp (CLEF eHealth 2020) is the public walkthrough: 1,000 clinical case reports, each coded by experts with
ICD-10-CM diagnoses and ICD-10-PCS procedures, with official English translations. It is licensed CC BY 4.0, needs no
registration, and comes with an official 500/250/250 train/dev/test split. Like MIMIC-IV, it is a long-tailed ICD-10
task: most codes are rare.

This page covers, in order:
1. building the dataset;
2. the five stages, one seed;
3. seven seeds and the comparison of PLANT with its baseline;
4. PLANT-D, the description head added at inference;
5. PLANT against a training-free LLM (RQ6 of the paper);
6. what to expect: the stored numbers, and a fresh rerun from this repository.

The evaluation protocol and the metrics are in [`docs/protocol.md`](../protocol.md).

## 1. Build the dataset

```bash
cd scripts
python3 create_codiesp.py
```

This downloads the corpus from Zenodo ([doi:10.5281/zenodo.3837305](https://doi.org/10.5281/zenodo.3837305)), checks
the archive against the MD5 that Zenodo publishes, and writes `~/.xcube/data/codiesp/codiesp_icd10_full.csv` (or under
`$XCUBE_HOME`). The output is deterministic. You should see:

```
verified codiesp.zip: MD5 0642277ab2e7234f7053316b57c5e28c matches Zenodo
cases: 1000  train=500  dev=250  test=250
unique codes: 3427  (ICD-10-CM 2557, ICD-10-PCS 870); in train: 2330
codes per case: mean 14.4, median 13; words per case: mean 300, median 280, max 955
dev code assignments: 3494; train freq 0: 662 (19%), 1-7: 1320 (38%), >=8: 1512 (43%)
test code assignments: 3721; train freq 0: 693 (19%), 1-7: 1348 (36%), >=8: 1680 (45%)
wrote 1000 cases to .../.xcube/data/codiesp/codiesp_icd10_full.csv
MD5 of the CSV: f63760483d3c3d1a295204d3997c7774
```

Each row holds the English `text` (lower-cased, as in the MIMIC CSVs), its codes in `labels` (`;`-separated), and the
official `split` (`train`/`dev`/`test`). Of the 3,427 codes, only 177 occur 8 or more times in training, and 1,097 never
occur in training.

Zenodo answers some download clients' default User-Agent with HTTP 403 from cloud IP ranges, so `create_codiesp.py`
downloads the archive itself with a plain client name and then checks its MD5.

## 2. Run the five stages (one seed)

```bash
cd scripts
nohup ./run_codiesp.sh > ~/codiesp_run.out 2>&1 &
cat ~/codiesp_logs/timeline.txt                    # stage start and end times
```

[`scripts/run_codiesp.sh`](../../scripts/run_codiesp.sh) runs the five stages in order, writes each stage's log to
`~/codiesp_logs/`, records GPU memory every 15 s, and stops at the first stage that fails: a non-zero exit status or an
error in its log. Nothing is uploaded: every stage runs
with `--skip_push_to_hub` and reads the previous stage's output from disk.

The settings it uses:

| Setting | Value | Note |
|---|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.3` | public; Stage 1 trains a LoRA adapter |
| `--max_length` | 512 (Stages 1, 2, 4, 5); 2048 (Stage 3) | longer notes are split into 512-token chunks with a 10-token overlap; 2048 covers every CodiEsp case in Stage 3 |
| Epochs | 1 (Stage 1); 20 (Stages 2, 5); 6 (Stage 4) | the best epoch on dev is kept. With 500 short training cases an epoch of Stage 2 is only 23 optimizer steps; at 6 epochs the baseline did not even learn the code frequencies (test P@15 2.7, against 14.2 for the frequency prior) |
| Batch size | 8 × 4 gradient accumulation (Stages 2, 5); 8 (Stage 1); 2 × 4 (Stage 4) | as in the MIMIC-IV-few runs |
| Learning rate | 3e-5 (Stages 2, 5); 1e-4 (Stage 4) | Stages 2 and 5 decay to 1e-6 after 5 warm-up steps; 3e-5 was chosen on dev from 1e-4 and 3e-5 |
| Checkpoint selection | note-level `r_precision` on dev (Stages 2, 5); `ndcg@25` on dev (Stage 4) | test is scored once, at the end |
| `--rare_threshold` | 8 | codes seen fewer than 8 times in training count as rare |
| MIG for Stage 4 | `MIG=neighbours` (default) | the neighbour MIG for rare and unseen codes ([`docs/design-paths/plant.md`](../design-paths/plant.md)); `MIG=train` uses the plain training-notes table, `MIG=prior` the description prior ([`mig-prior.md`](../design-paths/mig-prior.md)) |
| Seed | `PLANT_SEED=42` | seeds Stages 1, 2, 4 and 5; `PLANT_GPU` picks the GPU |

Every setting can be overridden from the environment, for example `EP_CLS=10 ./run_codiesp.sh`, and
`STAGES="2 5" TAG=_x ./run_codiesp.sh` reruns Stages 2 and 5 into separate directories, reusing the outputs of Stages 1,
3 and 4.

All outputs go to `tmp_codiesp/CODIESP/` next to the repository (`BASE` moves it):

| Stage | Output directory | Contents |
|---|---|---|
| 1 | `mistral7b_codiesp_icd10/` | LoRA adapter (109 MB) |
| 2 | `codiesp_icd10_classify_mistral7b/` | baseline classifier, `test_metrics.json`, saved dev and test predictions; plus `../labels_partition.json` |
| 3 | `codiesp_icd10_l2rboot_mistral7b/`, `..._nb/`, `mig_neighbours/` | MIG from training notes; the neighbour MIG table and its rank tables (read by Stage 4) |
| 4 | `codiesp_icd10_l2rtrain_mistral7b/` | the planted model (label queries and LoRA after learning-to-rank) |
| 5 | `codiesp_icd10_plantclassify_mistral7b/` | PLANT classifier, `test_metrics.json`, saved dev and test predictions |

Runtime and peak GPU memory of seed 1 on one H100 80GB (the other seeds took 79-87 minutes each):

| Stage | Minutes | Peak GPU memory |
|---|---|---|
| 1 | 1.0 | 52 GB |
| 2 | 18.7 | 35 GB |
| 3 (two passes with the neighbour MIG) | 3.9 | 3 GB |
| 4 | 42.4 | 15 GB |
| 5 | 18.2 | 36 GB |
| total | 84 | |

## 3. Seven seeds: PLANT against its baseline

To measure run-to-run variation, run several seeds in parallel, one GPU each, and compare the two models over all of
them:

```bash
CUDA_VISIBLE_DEVICES=0 accelerate config default --mixed_precision bf16   # one process per run
./run_codiesp_seeds.sh 1 2 3 4 5 6 7       # seed n on GPU n-1, outputs in ../tmp_codiesp_s<n>/
python3 eval_codiesp.py ../tmp_codiesp_s{1..7}
```

`eval_codiesp.py` scores both models from their saved test predictions, by code group, at chunk and note level, with
bootstrap intervals over test notes, a t interval over seeds and the spread across seeds, and writes
`results/eval_codiesp.md` and `results/eval_codiesp.json`.

**The primary result was fixed before the multi-seed run:** note-level R-precision on all codes, PLANT minus baseline.
PLANT counts as better if the 95% interval of the mean difference over seeds is above zero and PLANT leads in most seeds.
Results by code group and at chunk level are secondary.

**Outcome: PLANT is better.** Seven seeds (1-7), each with its own baseline and its own PLANT classifier; 250 test cases;
checkpoints selected on dev; test scored once. PLANT scores 27.2 and the baseline 23.0, a mean difference of **+4.2**,
95% interval [+3.0, +5.3], and PLANT leads in **all seven seeds**, by 1.7 to 6.4. This interval resamples the test
notes, jointly for all seeds, with the seeds held fixed; a t interval that treats the seeds as the replicates gives
[+2.8, +5.5]. MAP agrees: 24.8 against 19.1, +5.7 [+4.6, +6.8], PLANT ahead in every seed.

| Codes | Baseline | PLANT | PLANT − baseline | 95%, notes | 95%, seeds | PLANT leads |
|---|---|---|---|---|---|---|
| **All (2,947)** | 23.0 | 27.2 | **+4.2** | [+3.0, +5.3] | [+2.8, +5.5] | 7 of 7 |
| Seen in training (2,330) | 26.0 | 31.7 | +5.7 | [+4.2, +7.2] | [+3.9, +7.5] | 7 of 7 |
| Never seen (617) | 0.6 | 1.3 | +0.7 | [+0.2, +1.2] | [+0.1, +1.3] | 6 of 7 |
| Seen once (1,373) | 1.6 | 1.0 | −0.6 | [−1.4, +0.1] | [−1.8, +0.6] | 3 of 7 |
| Seen 2–7 times (780) | 10.8 | 5.7 | −5.1 | [−6.6, −3.7] | [−7.0, −3.3] | 0 of 7 |
| Seen 8+ times (177) | 34.8 | 48.5 | +13.7 | [+11.6, +16.0] | [+11.2, +16.2] | 7 of 7 |

The gain comes from codes seen in training, above all the frequent ones: +13.7 on codes with 8 or more training notes,
in every seed. PLANT is worse than the baseline on codes with 2–7 training notes, in every seed (−5.1), level with it on
codes seen once, and slightly better on codes never seen in training, where both models score close to zero. Ranking
every case's codes by training frequency, with no model, gives 13.7. At chunk level the two models tie on R-precision
(22.8 against 22.9, PLANT ahead in 4 of 7 seeds), and PLANT leads on chunk-level MAP in every seed (+1.5 [+0.6, +2.4]).

Per seed (all codes):

| Seed | Baseline | PLANT | PLANT − baseline [95%, notes] | MAP, baseline | MAP, PLANT |
|---|---|---|---|---|---|
| 1 | 21.6 | 26.0 | +4.4 [+2.7, +6.1] | 18.5 | 23.8 |
| 2 | 24.3 | 28.1 | +3.9 [+2.1, +5.6] | 20.2 | 25.5 |
| 3 | 21.0 | 27.4 | +6.4 [+4.7, +8.1] | 17.5 | 24.7 |
| 4 | 22.0 | 26.7 | +4.7 [+3.1, +6.2] | 17.9 | 23.9 |
| 5 | 23.3 | 28.1 | +4.8 [+3.3, +6.2] | 19.0 | 25.8 |
| 6 | 24.9 | 28.3 | +3.4 [+1.7, +5.1] | 20.5 | 26.0 |
| 7 | 23.9 | 25.6 | +1.7 [−0.0, +3.3] | 20.0 | 23.5 |

Full tables at both levels, and MAP for every group: [`results/codiesp/`](../../results/codiesp/). The same predictions
split into finer frequency bands (8-49, 50-199): [`results/codiesp_bands/`](../../results/codiesp_bands/), made by
[`scripts/codiesp_bands.py`](../../scripts/codiesp_bands.py).

**Choosing the MIG.** The neighbour MIG was chosen earlier, in single runs (seed 42, checkpoints selected per chunk),
against the plain training-notes table. It added 4.2 (note) / 3.1 (chunk) R-precision to PLANT, against a run-to-run
spread of about 1.4 between two `MIG=train` runs, and it was chosen on dev, where it scored 19.0 against 16.1 for
`MIG=train`, 17.6 for neighbour mapping of unseen codes alone and 17.7 for smoothing alone.

**Notes from the runs.**
- **Rank on logits.** Earlier versions ranked float32 sigmoid probabilities, which are exactly 1.0 above a logit of about
  16.6. Once the baseline grew confident its top codes tied, its dev R-precision appeared to collapse while its loss
  kept improving, and checkpoint selection moved to early epochs. All rankings now use the logits.
- **Stage 4 with the neighbour MIG.** In every seed, dev nDCG@25 rises from about 48 after epoch 1 to 54-55 by epochs
  5-6 and levels off; selection keeps epoch 5 or 6.
- **F1 needs a tuned threshold.** The ranking loss leaves the scores uncalibrated; at a fixed 0.5 nearly every code is
  predicted, so F1 is reported at a threshold tuned on dev (in logit space).
- **Ties in the stored baseline.** The stored logits are bfloat16. The baseline's logits sit far from zero, so a chunk
  has few distinct scores and ties are broken by column order. Breaking them at random instead moves the baseline by
  0.3 or less on dev; the most the rounding can cost it is +1.7 on all codes (Mistral). PLANT's range is 0.1 or less.
  [`scripts/tie_check.py`](../../scripts/tie_check.py) measures it.

## 4. PLANT-D: a description head at inference

PLANT's weakness is the rare codes: it scores close to zero on codes never seen in training and about 5 on codes seen
1-7 times. PLANT-D adds, at inference, the evidence that a code's official description occurs in the note, by a fixed
rule; nothing is trained on the descriptions. The design, the rule and why a trained version stalls:
[`docs/design-paths/plant-d.md`](../design-paths/plant-d.md).

```bash
cd scripts
# the head on the stored outputs of each seed (CPU, minutes): PLANT-D and baseline-D, and PLANT-D next to the
# stored PLANT. It builds the description keys itself (build_desc_keys.py: training notes and the official CodiEsp
# code lists only, downloaded to --codes_dir on first use and checked against Zenodo's MD5).
python3 posthoc_runs.py --csv ~/.xcube/data/codiesp/codiesp_icd10_full.csv \
    --tokenizer mistralai/Mistral-7B-Instruct-v0.3 --out ../plantd_runs \
    $(for s in 1 2 3 4 5 6 7; do echo --run mistral7b_s$s ../tmp_codiesp_s$s; done)
python3 eval_codiesp_rq6.py --runs mistral7b ../plantd_runs/mistral7b_s{1..7} \
    --tf mistral7b ~/tf_codiesp/scores_Mistral-7B-Instruct-v0-3_{zero,few}.npz     # see section 5 for the TF scores
```

`gamma` (1 for PLANT, 0.5 for the Mistral baseline, 1 for the Llama baseline) was chosen on dev before the test was
scored. Test, note-level R-precision, seed means (7 seeds Mistral, 5 seeds Llama):

| System | never seen | seen 1-7 | seen 8+ | all |
|---|---|---|---|---|
| Mistral PLANT (stored) | 1.3 | 4.3 | 48.5 | 27.2 |
| **Mistral PLANT-D** | 21.3 | 13.7 | 50.4 | **31.6** |
| Mistral baseline-D | 21.3 | 16.4 | 40.1 | 28.2 |
| Llama PLANT (stored) | 1.5 | 4.9 | 43.2 | 25.6 |
| **Llama PLANT-D** | 24.2 | 13.9 | 47.5 | **31.0** |
| Llama baseline-D | 24.2 | 13.1 | 25.0 | 20.6 |

PLANT-D minus PLANT, the success criterion fixed before the test was scored: Mistral +4.4 [+3.3, +5.6] on all codes, 7
of 7 seeds; Llama +5.5 [+4.2, +6.8], 5 of 5. Against the baseline given the same head, PLANT-D leads on all codes
(Mistral +3.4 [+2.1, +4.6], Llama +10.5) and on codes seen 8+ times, and trails on codes seen 1-7 times with Mistral
(−2.7 [−4.0, −1.4], 0 of 7). Never-seen codes are scored identically, by the description alone.

## 5. PLANT against a training-free LLM (RQ6 of the paper)

RQ6 compares PLANT with the same LLM fine-tuned without PLANT and with a training-free pipeline: the same LLM, off the
shelf and without seeing the label set, lists each case's diagnoses and procedures as short phrases (zero or two
in-context examples: TF-0, TF-2), and SapBERT links them to the code descriptions
([`scripts/train_free_codiesp.py`](../../scripts/train_free_codiesp.py)). The paper ran it on MIMIC-IV-few in single
runs; here it is repeated with several seeds and significance tests.

**Fixed before the runs:** note-level R-precision in four groups of codes (never seen, 1-7, 8+, all); the training-free
regime chosen per LLM on dev; primary comparison PLANT minus training-free in 8 cells (2 LLMs × 4 groups), with a 95%
bootstrap interval over test cases (2,000 resamples, seeds held fixed) and a two-sided paired permutation test (20,000
sign flips), Holm-adjusted over the 8 cells.

```bash
cd scripts
for m in mistralai/Mistral-7B-Instruct-v0.3 meta-llama/Llama-3.1-8B-Instruct; do for r in zero few; do
    python3 train_free_codiesp.py --model $m --mode $r --cache_dir ~/tf_codiesp      # needs jinja2>=3.1
done; done
MODEL=meta-llama/Llama-3.1-8B-Instruct BASE_PREFIX=../tmp_codiesp_llama ./run_codiesp_seeds.sh 1 2 3 4 5
python3 eval_codiesp_rq6.py --runs mistral7b ../tmp_codiesp_s{1..7} --runs llama8b ../tmp_codiesp_llama_s{1..5} \
    --tf mistral7b ~/tf_codiesp/scores_Mistral-7B-Instruct-v0-3_{zero,few}.npz \
    --tf llama8b ~/tf_codiesp/scores_Llama-3-1-8B-Instruct_{zero,few}.npz
```

Dev chose TF-2 for Mistral and TF-0 for Llama. Test:

| LLM | Codes | Training-free | PLANT | PLANT-D | PLANT − TF (Holm) | PLANT-D − TF (Holm) |
|---|---|---|---|---|---|---|
| Mistral-7B | never seen | 28.9 | 1.3 | 21.3 | −27.6, TF ahead | −7.7, TF ahead |
| | seen 1-7 | 23.6 | 4.3 | 13.7 | −19.4, TF ahead | −10.0, TF ahead |
| | seen 8+ | 37.2 | 48.5 | 50.4 | +11.3, PLANT ahead | +13.2, PLANT-D ahead |
| | all | 28.8 | 27.2 | 31.6 | −1.6, not distinguishable | **+2.7 [+0.6, +4.8], PLANT-D ahead** |
| Llama-3.1-8B | never seen | 27.4 | 1.5 | 24.2 | −25.8, TF ahead | −3.1, not distinguishable |
| | seen 1-7 | 26.3 | 4.9 | 13.9 | −21.4, TF ahead | −12.4, TF ahead |
| | seen 8+ | 44.8 | 43.2 | 47.5 | −1.6, not distinguishable | +2.7, not distinguishable |
| | all | 33.2 | 25.6 | 31.0 | −7.6, TF ahead | −2.2, not distinguishable |

The training-free pipeline is far ahead on codes with fewer than 8 training notes, for both LLMs. PLANT is ahead on codes
seen 8 or more times with Mistral. With the description head, PLANT-D leads over all codes with Mistral and is level with
the pipeline with Llama. Each training-free run takes about 5 minutes on one H100; each Llama seed about 1.5 hours. All
tables, MAP, the per-seed values and an echo check of the two-example prompt:
[`results/codiesp_rq6/`](../../results/codiesp_rq6/).

## 6. What to expect

The stored results above were produced on H100 GPUs with transformers 4.49.0 and peft 0.21.2. This repository pins
transformers 4.51.3 and peft 0.21.3 (`requirements/constraints.txt`), which the later work used.

**Fresh rerun from this repository** (2026-12-01, seed 1, one H200, the pinned versions; the dataset rebuilt from
Zenodo with the same MD5): baseline 20.8, PLANT 25.5, **PLANT − baseline +4.7 [+3.0, +6.4]**, against +4.4 [+2.7, +6.1]
for the stored seed 1; by group, +15.9 on codes seen 8+ times and −4.1 on codes seen 2-7 times. Details:
[`results/codiesp_rerun_2026-12-01/`](../../results/codiesp_rerun_2026-12-01/README.md).

Expect run-to-run differences of the size seen across the seven seeds (PLANT − baseline from +1.7 to +6.4 on all codes),
and small differences from the GPU type and library versions; the comparison of PLANT with its baseline should keep its
sign.
