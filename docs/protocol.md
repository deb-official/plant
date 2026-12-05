# Evaluation protocol and metrics

These rules hold for every dataset with a `split` column (CodiEsp, EURLEX57K, and MIMIC CSVs built as in
[`docs/reproduce/mimic.md`](reproduce/mimic.md)).

## Splits

- **Stages 1 and 3 use the training rows only.** The LLM is adapted on training notes (Stage 1), and MIG is computed
  from training notes and their codes (Stage 3). Without a `split` column, the training rows are those with
  `is_valid == False`.
- **Checkpoints are selected on dev, and test is scored once.** When `split` has `dev` (or `val`) rows, Stages 2, 4 and
  5 train on `train` and evaluate on dev after every epoch. The Trainer keeps the best epoch by
  `--metric_for_best_model`. Stage 4 never sees the test rows. Stages 2 and 5 then score the test rows once with the
  selected checkpoint and write `test_metrics.json`. CSVs without a `split` column keep the older two-way behaviour:
  train on `is_valid == False`, evaluate on `is_valid == True`.
- **Frequency buckets count training occurrences only.** `zero` codes never occur in training. `rare` codes occur fewer
  than `--rare_threshold` times, and `rare` includes `zero`. `few` codes are the rare codes that do occur in training.
  `head` (also `not_rare`) codes occur at least `--rare_threshold` times. Metric names carry the bucket, for example
  `few_r_precision`. The buckets are written to `labels_partition.json` by Stage 2.

## Notes and chunks

Stages 2 and 5 split each note into 512-token chunks with a 10-token overlap and train per chunk: each chunk is one
example, labelled with all of its note's codes. Evaluation pools each note's chunks, a code's score being its maximum
over the chunks, and scores one ranking per note, which is the task: one set of codes per clinical case. Checkpoint
selection, the dev-tuned F1 threshold and `test_metrics.json` are all per note. Chunk-level R-precision and MAP are
logged as `chunk_r_precision` and `chunk_map`; `PLANT_EVAL_LEVEL=chunk` restores per-chunk scoring, and
`scripts/eval_codiesp.py` reports both levels. CodiEsp cases average 1.5 chunks; MIMIC discharge summaries are much
longer. On EURLEX57K every document is cut to one chunk (`scripts/create_eurlex57k.py`), and the comparisons there use
the first chunk only (`scripts/first_chunk.py`, `scripts/rd_dev_eval.py`).

## Metrics

How informative a top-k metric is depends on how many codes a note carries: a note with fewer than k codes cannot reach
P@k = 1. CodiEsp cases carry 14.4 codes on average, but the median is 13, and the 10th, 25th, 75th and 90th percentiles
are 5, 8, 19 and 26. So 58-60% of cases have fewer than 15 codes. The metrics are chosen with that spread in mind:

| Metric | Key | Definition |
|---|---|---|
| R-precision | `r_precision` | Precision among a note's top-R codes, where R is that note's own number of codes. It adapts to every note, needs no k, and is the checkpoint-selection metric. |
| MAP | `map` | Mean over notes of average precision: the precision at the rank of each of the note's codes, averaged. CodiEsp's official metric. |
| P@k, R@k | `precision_at_k`, `recall_at_k` | Top-k precision and recall for k ∈ {1, 5, 8, 15, 25}: 5 and 8 are about the 10th and 25th percentiles of CodiEsp's codes per note, 15 the mean, 25 the 90th percentile. Set k with `--k_values` for another dataset. |
| PSP@k | `psp_at_k` | Propensity-scored P@k, which credits correct rare codes more. |
| F1 (tuned) | `f1_micro_tuned`, `f1_macro_tuned` | F1 at one global decision threshold, chosen to maximize micro-F1 on dev and then applied to test. The untuned `f1_micro` and `f1_macro` use a fixed 0.5 and are only per-epoch diagnostics. |

Per-bucket versions (`zero_`, `few_`, `rare_`, `head_`) rank only the codes in the bucket. For R-precision and MAP, R
counts the note's codes in that bucket, and the mean runs over the notes that have at least one such code. Per-bucket
P@k and R@k instead average over all notes, and a note with no code in the bucket contributes 0.

All rankings use the logits, never sigmoid probabilities: float32 sigmoids are exactly 1.0 above a logit of about 16.6,
and confident models would tie.

## Statistics used in the comparisons

- **Over test notes:** 95% bootstrap intervals that resample the test notes jointly for all seeds, with the seeds held
  fixed (2,000 resamples).
- **Over seeds:** a t interval that treats the seeds as the replicates, and the number of seeds in which one system leads.
- **Tests:** two-sided paired permutation tests over test notes (sign flips of the per-note differences, 20,000
  permutations), Holm-adjusted within a family of cells, where a family is defined before the test is scored.

The pre-registered comparisons are in [`docs/preregistrations/`](preregistrations/); the CodiEsp primary result was
fixed before its multi-seed run ([`docs/reproduce/codiesp.md`](reproduce/codiesp.md), section 3).
