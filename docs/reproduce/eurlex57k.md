# Reproducing PLANT on EURLEX57K (public data, a second domain)

EURLEX57K (Chalkidis et al., 2019) holds 57,000 English EU legislative documents, each annotated with EUROVOC concepts.
Unlike CodiEsp, its labels are mostly frequent: 88.8% of dev and 89.2% of test gold pairs belong to labels seen 8 or more
times in the subset's training documents. It tests whether PLANT's picture changes in another domain, with a newer
backbone (Qwen3-8B) and without Stage 1.

The protocol was fixed before any model was trained or any test document was scored, then amended once, before test
was read, and extended by a pre-registered undertraining test. All of it is recorded verbatim in
[`docs/preregistrations/eurlex57k-rq6-2026-11-27/`](../preregistrations/eurlex57k-rq6-2026-11-27/PREREGISTRATION.md).
This page shows how to run it and what it found.

## 1. Build the subset

```bash
cd scripts
python3 create_eurlex57k.py          # or --raw DIR with train/dev/test.jsonl and eurovoc_concepts.jsonl already downloaded
```

It downloads the authors' Internet Archive item EURLEX57K (CC BY-ND 4.0), checks every file against the MD5 the item
publishes, and draws a fixed subset with seed 20261127: 10,000 training, 1,000 dev and 2,000 test documents. Each
document's title, header, recitals and articles are cut to the longest prefix of whole words that Qwen3-8B encodes in 510
tokens, so every document is one 512-token chunk and every system reads the same text. It writes
`~/.xcube/data/eurlex57k/eurlex57k_full.csv`, `eurovoc_labels.tsv` (the EUROVOC English titles, used as label
descriptions) and `manifest.json` (sources, MD5s, settings and the document ids of each split).

## 2. Train the baseline and PLANT (one seed)

```bash
cd scripts
PLANT_SEED=1 BASE=../tmp_eurlex_s1 TAG=_s1 ./run_eurlex57k.sh
```

[`scripts/run_eurlex57k.sh`](../../scripts/run_eurlex57k.sh) runs Stages 2-5 with Qwen3-8B. Its differences from the
CodiEsp runner:
- **No Stage 1:** Stages 2 and 4 both start from the base LLM with a fresh LoRA.
- **`MIG=train`:** the neighbour MIG relies on ICD-10 code prefixes, which EUROVOC concept ids do not have.
- **Fewer epochs**, because there are 20 times more training documents: Stages 2 and 5 train for 3 epochs at 3e-5
  (CodiEsp's value, not tuned here) with batch 8; Stage 4 trains for 2 epochs at 1e-4 with batch 2 × 4.
- **transformers 4.51.3**, which Qwen3 needs. transformers' own AdamW was removed before that version, so Stages 2 and 5
  use a verbatim copy of it ([`scripts/legacy_adamw.py`](../../scripts/legacy_adamw.py)).

A seed takes about 5 GPU-hours on one H100. Run seeds 1-3 for the comparisons below. `EP_CLS`, `EP_L2R` and `STAGES`
override the settings as in the CodiEsp runner. `DATASET_BASE=eurlex57k_smoke SOURCE_URL=XURLs.EURLEX57K_SMOKE` runs a
small smoke-test subset.

## 3. The training-free pipeline and PLANT-D

```bash
cd scripts
python3 train_free_eurlex.py --model Qwen/Qwen3-8B --mode zero      # TF-0
python3 train_free_eurlex.py --model Qwen/Qwen3-8B --mode few       # TF-2
```

The pipeline of the CodiEsp training-free baseline, with the domain-specific parts replaced: Qwen3-8B (thinking off,
greedy decoding) lists the subjects of each act as short index terms, without seeing the label set, with zero or two
hand-authored examples. A sentence encoder links them to the EUROVOC titles; the regime and the linker
(all-mpnet-base-v2, bge-large-en-v1.5 or e5-large-v2) are chosen together on dev.

The stored predictions contain short "tail" chunks: the chunker steps 500 tokens, so a 501-510-token document gets a
second chunk holding only its last tokens. The primary comparison pools each document's first chunk only (the chunk
that holds the whole document); this was decided before test was read.

```bash
CSV=~/.xcube/data/eurlex57k/eurlex57k_full.csv
python3 first_chunk.py --csv $CSV --out ../fc ../tmp_eurlex_s1 ../tmp_eurlex_s2 ../tmp_eurlex_s3
python3 posthoc_eurlex.py --csv $CSV --labels ~/.xcube/data/eurlex57k/eurovoc_labels.tsv --tokenizer Qwen/Qwen3-8B \
    --out ../plantd_eurlex --run s1 ../fc/tmp_eurlex_s1 --run s2 ../fc/tmp_eurlex_s2 --run s3 ../fc/tmp_eurlex_s3
T=~/tf_eurlex        # the training-free score files written by train_free_eurlex.py
TF="--tf qwen38b $T/scores_Qwen3-8B_zero__mpnet.npz $T/scores_Qwen3-8B_zero__bge-large.npz $T/scores_Qwen3-8B_zero__e5-large.npz \
    $T/scores_Qwen3-8B_few__mpnet.npz $T/scores_Qwen3-8B_few__bge-large.npz $T/scores_Qwen3-8B_few__e5-large.npz"
python3 eval_eurlex_rq6.py --runs qwen38b ../plantd_eurlex/s{1,2,3} $TF --out ../results_eurlex/familyA_plantd
python3 eval_eurlex_rq6.py --runs qwen38b ../fc/tmp_eurlex_s{1,2,3} $TF --out ../results_eurlex/familyB_plant
python3 eval_eurlex_rq6.py --runs qwen38b ../plantd_eurlex/s{1,2,3}_vs_plant $TF --out ../results_eurlex/plantd_vs_plant
```

Each `eval_eurlex_rq6.py` call applies Holm over its own 4 cells. In the third call, the "baseline" slot holds the stored
PLANT, so it reads as PLANT-D minus PLANT.

## 4. Results (test, 3 seeds, first chunk)

R-precision × 100, mean over seeds 1-3 (the training-free pipeline is one deterministic run, TF-2 with bge-large, chosen
on dev):

| System | never seen | seen 1-7 | seen 8+ | all |
|---|---|---|---|---|
| baseline | 0.6 | 10.6 | 59.8 | **56.6** |
| PLANT | 1.9 | 3.2 | 50.4 | 47.9 |
| baseline-D | 40.3 | 24.3 | 56.3 | 53.5 |
| PLANT-D | 40.3 | 23.0 | 52.9 | 51.1 |
| training-free (TF-2) | 38.7 | 13.5 | 26.8 | 21.4 |
| training-frequency prior | 0.9 | 0.2 | 7.8 | 7.6 |

| Comparison | never seen | seen 1-7 | seen 8+ | all |
|---|---|---|---|---|
| **PLANT-D − training-free (primary)** | +1.6 [−6.6, +9.8], n.s. | +9.5 [+6.6, +12.3] | +26.1 [+24.7, +27.5] | **+29.7 [+28.3, +31.0]** |
| PLANT − training-free | −36.9 [−45.5, −28.7] | −10.4 [−13.0, −8.1] | +23.6 [+22.1, +25.1] | +26.5 [+25.0, +27.9] |
| PLANT − baseline | +1.3 [+0.1, +2.6] | −7.4 [−8.8, −6.0] | −9.3 [−10.1, −8.5] | **−8.7 [−9.4, −8.0]** |
| PLANT-D − baseline-D | 0.0 (identical) | −1.3 [−2.7, −0.0], n.s. | −3.4 [−4.1, −2.7] | −2.4 [−3.0, −1.7] |
| PLANT-D − PLANT | +38.4 [+30.2, +46.9] | +19.8 [+17.1, +22.6] | +2.5 [+1.9, +3.1] | +3.3 [+2.7, +3.9] |

**What it shows.** PLANT, with or without the description head, is far ahead of the training-free LLM: legal topics are
abstract, and the pipeline's index terms link poorly to EUROVOC titles. But **PLANT trails the fine-tuned baseline** on
EURLEX57K, by 8.7 on all labels, in every seed.

**Undertraining test.** It was pre-registered to test whether the deficit comes from too few epochs (3× the epochs in
Stages 2, 4 and 5). Every system gains from the longer schedule, the baseline most, so the gaps widen: PLANT − baseline
−9.6 [−10.3, −8.9] and PLANT-D − baseline −7.3 [−8.0, −6.6] over seeds 1-3, both "not explained" by the pre-set rule.
At 9 epochs: baseline 64.2, PLANT 54.6, baseline-D 58.7, PLANT-D 56.9 (all labels); PLANT-D − training-free +35.5
[+34.2, +36.8].

## 5. After this: the redesign (dev only)

The EURLEX57K deficit started the redesign of how the attention is planted and read out:
- frozen-LLM planting ([`frozen-planting.md`](../design-paths/frozen-planting.md));
- soft planted attention at a measured temperature, W1-D ([`heads.md`](../design-paths/heads.md));
- the optimizer and loss fixes ([`optimizer-and-fixes.md`](../design-paths/optimizer-and-fixes.md)).

On EURLEX57K dev with Qwen3-8B these close most of the gap but not all of it. The same recipe is level with the baseline
on Llama-3.1-8B and ahead of it on Mistral-7B ([`backbones.md`](../design-paths/backbones.md)). These are dev results.
The confirmatory test on new seeds has not been run.
