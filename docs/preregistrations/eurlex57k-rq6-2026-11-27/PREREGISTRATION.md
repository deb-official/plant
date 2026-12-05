# RQ6 on EURLEX57K with Qwen3-8B: protocol, fixed before the runs

Written on 2026-11-27, before any EURLEX57K model was trained or any test document was scored.

## Why

On CodiEsp, PLANT with the inference-time description head (PLANT-D) beat the training-free LLM pipeline on all
codes for Mistral-7B, but lost on codes seen 0-7 times. 57% of CodiEsp's gold codes sit in those groups. The user
asked whether the picture changes on a public dataset whose labels are mostly frequent, with a newer Llama-style
LLM and no Stage 1.

## Data

EURLEX57K (Chalkidis et al., 2019), from the authors' Internet Archive item (CC BY-ND 4.0), built by
`scripts/create_eurlex57k.py`:
- **Subset:** 10,000 training, 1,000 dev and 2,000 test documents, drawn uniformly with seed 20261127.
- **Labels:** EUROVOC concepts, 5.1 per document. The 3,011 labels seen in training account for 88.8% of dev
  and 89.2% of test gold pairs in the 8+ group. Never seen: 1.4% (131 test labels). Seen 1-7: 9.4% (654 test
  labels).
- **Text:** title, header, recitals and articles, cut to the longest prefix of whole words that Qwen3-8B encodes
  in 510 tokens. That is one 512-token chunk per document, and the same text for every system.
- **Label descriptions:** the EUROVOC English titles.

## Systems

All systems use Qwen3-8B (`Qwen/Qwen3-8B`) and 3 seeds.

| System | What |
|---|---|
| baseline | Stage 2: MultilabelICDClassifier on Qwen3-8B with a fresh LoRA (no Stage 1) |
| PLANT | Stages 3-5: plain MIG on the training documents (MIG=train), Stage 4 from Qwen3-8B, Stage 5 |
| PLANT-D, baseline-D | the description head applied at inference to the stored outputs (`scripts/posthoc_eurlex.py`): kappa 1; gamma 0.5 or 1, chosen per model on dev |
| TF-0, TF-2 | `scripts/train_free_eurlex.py`: Qwen3-8B (thinking off, greedy, up to 512 new tokens) lists index terms, with zero or two hand-authored examples. A general sentence encoder links them to the EUROVOC titles; the score is the max cosine. The regime and the linker (all-mpnet-base-v2, bge-large-en-v1.5 or e5-large-v2) are chosen together on dev |

**Settings:**
- Stages 2 and 5: 3 epochs, learning rate 3e-5 (CodiEsp's value, not tuned here), batch 8.
- Stage 4: 2 epochs, learning rate 1e-4, batch 2 x 4. Decided before seed 1 from the smoke test (300 documents,
  H100 SXM5):
  - Stage 4 trains at about 0.23 s per chunk, about 40 minutes per epoch at 10,000 documents;
  - with Stages 2 and 5 at about 0.14 s per chunk, a seed takes about 5 GPU-hours, within the approved budget.
  - So 2 epochs for every seed.
- If the dev-selected checkpoint of Stage 2 or Stage 5 is its last epoch in at least 2 of the 3 seeds, the
  results are reported as possibly undertrained. No extension is run within this budget.
- Checkpoints are selected by dev note-level R-precision (Stage 4: dev nDCG@25).
- Changes from the CodiEsp protocol: no Stage 1 (the user's request), MIG=train (EUROVOC ids have no code
  prefixes for the neighbour MIG), fewer epochs (20x more training documents), and transformers 4.51.3 (Qwen3).
- transformers' own AdamW was removed before 4.51, so Stages 2 and 5 use a verbatim copy of it
  (`scripts/legacy_adamw.py`).

Both the training-free pipeline and PLANT-D read the EUROVOC titles only, nothing richer.

The two hand-written examples are invented. One dev document, and no test document, shares the topic of one of them
(private storage of olive oil). The effect on choosing the regime on dev is negligible.

PLANT-D's description tokens are taken as they read inside running text (`build_desc_keys.inner_ids`). Byte-level
BPE tokenizers (Qwen3, Llama-3) otherwise encode a title's first word differently from the documents. With the fix,
the share of training (document, gold label) pairs with any match rises from 44% to 73% for Qwen3; Mistral's
CodiEsp keys are unchanged.

## Metric

- Note-level R-precision x 100, each label's maximum over a document's chunks.
- Groups by number of training documents, as in RQ6: never seen (0), seen 1-7, seen 8+, all; secondary: once, 2-7.
- **Ties broken at random, in expectation.** Every stored model's logits are bf16-rounded, and breaking ties by
  column order can favour or penalise a model by chance. The column-order version of the CodiEsp scripts is
  reported beside it.

## Tests (`scripts/eval_eurlex_rq6.py`)

The tests are as in the CodiEsp RQ6:
- the difference of the means over seeds;
- a 95% bootstrap interval over test documents, with the seeds fixed;
- a two-sided paired sign-flip permutation test over test documents;
- the number of seeds ahead, and a t interval over seeds.

| Family | Cells | Correction |
|---|---|---|
| **A (primary): PLANT-D - TF** | never seen, seen 1-7, seen 8+, all | Holm over 4 |
| **B: PLANT - TF** (RQ6 as in the paper) | the same 4 | Holm over 4 |
| secondary | PLANT - baseline; PLANT-D - PLANT; PLANT-D - baseline-D | Holm within each |

The question is answered by family A: in which of the four groups PLANT-D is ahead of, behind, or not
distinguishable from the training-free pipeline. Family B and the secondary families are reported in full,
whatever they show.

PLANT-D's gamma is chosen on dev with the same random-tie R-precision.

### Commands

Run on CPU after the runs; `S1..S3` are the stored runs, `T` the training-free cache, `P` the PLANT-D output of
`posthoc_eurlex.py`:

```bash
TF="--tf qwen38b $T/scores_Qwen3-8B_zero__mpnet.npz $T/scores_Qwen3-8B_zero__bge-large.npz $T/scores_Qwen3-8B_zero__e5-large.npz \
    $T/scores_Qwen3-8B_few__mpnet.npz $T/scores_Qwen3-8B_few__bge-large.npz $T/scores_Qwen3-8B_few__e5-large.npz"
python3 posthoc_eurlex.py --csv CSV --labels eurovoc_labels.tsv --tokenizer Qwen/Qwen3-8B --out $P --run s1 $S1 --run s2 $S2 --run s3 $S3
python3 eval_eurlex_rq6.py --runs qwen38b $P/s1 $P/s2 $P/s3 $TF --out results/familyA_plantd      # A: PLANT-D - TF (+ PLANT-D - baseline-D)
python3 eval_eurlex_rq6.py --runs qwen38b $S1 $S2 $S3 $TF --out results/familyB_plant            # B: PLANT - TF (+ PLANT - baseline)
python3 eval_eurlex_rq6.py --runs qwen38b $P/s1_vs_plant $P/s2_vs_plant $P/s3_vs_plant $TF --out results/plantd_vs_plant   # PLANT-D - PLANT
```

Each call applies Holm over its own 4 cells. In the third call the "baseline" slot holds the stored PLANT.

## Amendment: tail chunks (2026-11-27, 6:00 PM EST / 23:00Z, before any test document was scored)

**What was found.** After Stage 2 had finished on all three seeds, its saved predictions held 3,549 test chunks for
2,000 documents. The chunker of Stages 2 and 5 (`chunk_text` in `multilabel_classify.py`; Stages 3 and 4 use the
same windows) takes 510 tokens per window and steps 500 tokens, because of a 10-token overlap. A document of 501-510
tokens therefore gets a second chunk that holds only its last 1-10 tokens, all of them already in the first chunk.

- **Share of documents with a tail chunk:** 77.0% of training, 74.8% of dev and 77.4% of test documents.
- **"One 512-token chunk per document"** (Data, above) is true of the text but not of the stored chunks.
- **Dev effect, the only run scored so far** (seed 2 baseline, all labels, ties at random), comparing the two ways
  of pooling a document's chunks:

  | Pooling | Dev R-precision |
  |---|---|
  | Maximum over all stored chunks | 51.0 |
  | First chunk only | 55.0 |

  The tail chunk sets a label's maximum in 17.7% of the (document, label) pairs that have one. It predicts from at
  most 10 tokens.

**Decision, made before test was read.**
- **Primary:** pool each document's first chunk only, the chunk that holds the whole document, as the design above
  intended.
  - `scripts/first_chunk.py` copies the stored predictions without the tail chunks. It checks that each document's
    chunks are consecutive, that a document has two exactly when it has more than 500 tokens, and that none has more
    than 510.
  - `posthoc_eurlex.py` (gamma on dev, with the same pooling) and `eval_eurlex_rq6.py` then run on the copies
    unchanged.
- **Beside it:** the pooling fixed above, the maximum over all stored chunks, is run in full and reported in every
  table.
- **Unchanged:** the systems, the tests, the families, and the training-free pipeline (one prompt per document, so no
  chunks).
- **A limitation, not fixed:** the tail chunks were also in training, for Stages 2 to 5 of every seed. Checkpoints
  were selected with the all-chunk dev metric. Removing the tail chunks from training needs new runs.

### Commands under the amendment

```bash
python3 first_chunk.py --csv CSV --out FC $S1 $S2 $S3          # FC/<name of each S>/EURLEX57K/...
python3 posthoc_eurlex.py --csv CSV --labels eurovoc_labels.tsv --tokenizer Qwen/Qwen3-8B --out $PF --run s1 FC/<S1> --run s2 FC/<S2> --run s3 FC/<S3>
# then the three eval_eurlex_rq6.py calls above, with FC/<S*> for $S* and $PF for $P
```

## Undertraining test on one seed (2026-11-27, 11:05 PM EST, before the runs)

**Why.** Dev selected the last epoch of Stages 2, 4 and 5 in all three seeds, so the results above are flagged as
possibly undertrained. PLANT trails the baseline (all labels, first chunk: -8.7 over 3 seeds; seed 1: -8.2), and
PLANT-D trails the plain baseline (post hoc: -5.4; seed 1: -5.5). The user asked to test, on one seed, whether these
deficits come from undertraining. PLANT-D is PLANT's outputs passed through the description head (nothing in the
head is trained), so it inherits PLANT's training and is re-applied to the new outputs.

**What is run.** Seed 1, the code of 4623d3b (the tarball the three seeds ran, MD5 aaac8d616185...), only the epochs
changed, three times the first round's in every trained stage:
- baseline: Stage 2, 3 -> 9 epochs (`EP_CLS=9`);
- PLANT: Stage 4, 2 -> 6 epochs (`EP_L2R=6`), and Stage 5, 3 -> 9 epochs (`EP_CLS=9`). Stage 3 is rerun too: the
  store kept neither Stage 4's model (the planted label queries that Stage 5 loads) nor Stage 3's matrices.
- Unchanged: the data and its chunks (tail chunks included), learning rates and their schedules (stretched over the
  longer runs), batch sizes, checkpoint selection on dev (Stages 2 and 5: R-precision; Stage 4: nDCG@25), seed.
- Where: Explorer, `multigpu` partition, one H200 per job, two jobs: the baseline
  (`STAGES="2" EP_CLS=9 BASE=../tmp_eurlex_s1xb TAG=_s1xb PLANT_SEED=1`) and PLANT
  (`STAGES="3 4 5" EP_CLS=9 EP_L2R=6 BASE=../tmp_eurlex_s1xp TAG=_s1xp PLANT_SEED=1`, with Stage 2's
  `labels_partition.json`, identical in the three seeds, placed in its base dir). The environment reproduces the
  boxes' package versions (torch 2.7.0, transformers 4.51.3, peft 0.21.3, accelerate 1.15.0, numpy 1.26.0). Both
  arms run on the same GPU type; the first round ran on H100s.

**Evaluation.** As above, with one seed: bootstrap over test documents (the seed fixed), no seed-level interval.
First-chunk pooling is primary, all chunks beside. PLANT-D and baseline-D are re-made with `posthoc_eurlex.py`
(gamma chosen on dev from {0.5, 1}).

**Decision rule**, test, all labels, first-chunk pooling:
- primary: G = PLANT(9 epochs) - baseline(9 epochs); 3-epoch value for seed 1: -8.2.
  - explained by undertraining, if the 95% interval of G reaches 0;
  - partly explained, if G >= -4.1 (the gap at least halves) but its interval stays below 0;
  - not explained, if G < -4.1.
- the same rule for G_D = PLANT-D(9) - baseline(9); 3-epoch value for seed 1: -5.5, half -2.75.
- reported beside, without a verdict: every label group; all-chunk pooling; each system's 9-epoch minus 3-epoch score
  (the 3-epoch runs are the stored seed-1 runs, on H100); the dev curves and whether dev again picks the last epoch.
  With a learning rate that decays to near zero, the last epoch tends to win on dev even when training has converged,
  so the gap decides, not where dev peaks.

### Amendment (2026-11-27, 11:13 PM EST, before any run started): the three seeds in parallel

The poster goes to print before Sunday 2026-11-29, 7 PM EST, and the results are needed by Saturday evening. Running
seed 1 first, and seeds 2 and 3 only if it pointed to undertraining, would not fit. So seeds 2 and 3 run now, in
parallel with seed 1, with the same settings (`PLANT_SEED=2` / `3`; `BASE` and `TAG` with `s2x` / `s3x`).
- The test's verdict stays seed 1's, by the rule above.
- With the three seeds, the 3-seed comparison is also reported with the families' tests (bootstrap over documents with
  the seeds fixed, sign-flip permutation, seeds ahead): G and G_D over the three seeds against their 3-epoch values
  (-8.7 and -5.4), with the same thresholds (half: -4.35 and -2.7).
- Where: Explorer, the PLANT arms on `multigpu` (24 h) and the baseline arms on `gpu` (8 h; Stage 2 takes about 3 h).
  A PLANT arm that has not started on Explorer by 1:30 AM EST on 2026-11-28 runs on a Lambda H100 instead, with the
  same code, data and settings. The GPU type and environment are recorded per arm.
- The Explorer environment pins the boxes' versions of the packages that shape training and data (torch 2.7.0 from
  PyPI, transformers 4.51.3, tokenizers 0.21.4, datasets 5.0.1, peft 0.21.3, accelerate 1.15.0, numpy 1.26.0 and
  others); the boxes' Ubuntu system packages resolve normally.

### Result (2026-11-28): not explained by undertraining

All six arms ran on Explorer H200s: the baselines from 11:37 PM to 5:12 AM EST, the PLANT arms done at 9:01, 9:29 and
11:54 AM. Scripts as run: `scripts/eurlex_undertraining/` (evaluation: `ut_eval.sbatch`, the first round's tools
plus `ut_check.py`, `ut_devcurves.py`, `ut_verdict.py`). Outputs without weights, MD5-verified on aicr and the
explorer mirror: `artifacts/EURLEX57K-RQ6-2026-11-27/undertraining/` (its README has every table).

Test, all labels, first chunk, 95% bootstrap interval over test documents with the seeds fixed:

| Gap | Seeds | 3 epochs | 9 epochs | Half of the 3-epoch gap | Verdict |
|---|---|---|---|---|---|
| G = PLANT - baseline | 1 (the test's verdict) | -8.2 | -10.5 [-11.4, -9.6] | -4.1 | not explained |
| G_D = PLANT-D - baseline | 1 (the test's verdict) | -5.4 (written -5.5 above) | -8.3 [-9.2, -7.4] | -2.75 | not explained |
| G | 1-3 | -8.7 | -9.6 [-10.3, -8.9]; seeds [-12.6, -6.7] | -4.35 | not explained |
| G_D | 1-3 | -5.4 | -7.3 [-8.0, -6.6]; seeds [-10.3, -4.3] | -2.7 | not explained |

- Every system gains from the longer schedule, in every seed (all labels, first chunk, mean over seeds): baseline
  56.6 -> 64.2, PLANT 47.9 -> 54.6, baseline-D 53.5 -> 58.7, PLANT-D 51.1 -> 56.9. The baseline gains most, chiefly
  on labels seen 1-7 times (10.6 -> 29.3, against PLANT 3.2 -> 6.5), so both gaps widen. The baseline is ahead on
  both gaps in 3 of 3 seeds.
- PLANT-D - TF at 9 epochs: never seen +1.6 (n.s.), seen 1-7 +10.2, seen 8+ +32.4, all +35.5 [+34.2, +36.8]. Family
  A's verdicts are unchanged.
- All chunks, beside: G -10.8, G_D -5.8, the baseline ahead in 3 of 3 seeds.
- Dev picked an epoch before the last in 8 of 9 stage runs (Stage 2: epochs 7, 4, 7 of 9; Stage 4: 3, 4, 4 of 6;
  Stage 5: 7, 9, 7 of 9, seed 2's curve flat from epoch 5 at 42.0-42.7). By the first round's rule (the last epoch in
  at least 2 of 3 seeds) the 9-epoch runs are not flagged as possibly undertrained.
- Checks: the dry run, with the stored runs standing in, gave every 9 - 3 difference as 0. The stored 3-epoch runs,
  re-scored by the same pipeline, match the first round's tables (244 of 244 numbers per pooling). Gamma was 0.5 for
  both models in every run.
- Notes:
  - Seed 1's 3-epoch G_D, written above as -5.5, is -5.44 (half -2.72); this cannot change the verdict.
  - Seeds 2 and 3's baselines ran one after the other on `multigpu`, not on `gpu`, because the `gpu` start estimates
    were too late.
  - Seed 3's PLANT arm started at 12:38 AM, before the Lambda cutoff. It failed twice in Stage 3 (memory thrashing
    at 96 GB, then a stale cache), and its fourth attempt ran from 2:42 AM, still on Explorer.
  - The first seed-1 evaluation job failed after 5 s on a script line the dry run never reached. It was fixed before
    any score existed.
