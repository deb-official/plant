# Large label spaces: candidate labels, clusters and factorised label queries

**Idea.** Stages 2, 4 and 5 score every label against every chunk. That is fine for thousands of labels (CodiEsp 3,427,
MIMIC-IV 7,942, EURLEX57K 3,205) but not for millions: Amazon-3M has about 2.81M labels. This path makes the pipeline
score a bounded set of labels per document. Labels are grouped into clusters; a light router shortlists clusters per
document; the label-level stages score only the true labels plus same-cluster negatives. A low-rank factorisation of
the per-label query table keeps its memory bounded.

**Status: implemented and smoke-tested on a sample; never run at full scale.** The full-scale run needs choices the
notes leave open (router, budget, cluster count). The sample-scale smoke test ran all five stages on a 600-document,
150-label sample built by `create_amazon3m_sample.py`. Nothing here changes the default pipeline: every switch is off
unless given.

## Switches and scripts

| Piece | Where | What it does |
|---|---|---|
| `--label_space=cluster` | `scripts/bootl2r.py`, `scripts/learning2rank.py`, `scripts/multilabel_classify.py` | run a stage at cluster granularity (Stage 3 per cluster; the Stage 4 router) instead of per label |
| `--candidate_budget=B` | `scripts/learning2rank.py`, `scripts/multilabel_classify.py` | score at most B labels per document: its true labels plus same-cluster negatives |
| `--label_embed_rank=r` | `scripts/learning2rank.py`, `scripts/multilabel_classify.py` | factorise the (labels × hidden size) query table into rank r |
| `scripts/build_label_clusters.py` | Stage 2's `labels_partition.json` → clusters | groups labels into a flat set of clusters (sentence-embedding k-means) |
| `scripts/aggregate_cluster_mig.py` | after per-cluster Stage 3 runs | combines the per-cluster MIG files into the single file set Stage 4 reads |
| `scripts/create_amazon3m_sample.py` | before any run | a frequency-filtered sample (top-k labels first, then rows), for smoke tests; also builds the EURLex-4K and Wiki10-31K subsets of RQ5 |
| `chunked_approxNDCG_loss` | `xcube/l2r/models/core.py` | Stage 4's loss chunked over labels under checkpointing, so peak memory does not grow with the label count |

## How to run

The full plan, the phase-by-phase notes and the sample-scale commands are in
[`docs/notes/README_AMAZON3M.md`](../notes/README_AMAZON3M.md) (run notes of the time; dataset URLs there are out of date).
The data must be obtained from the Extreme Classification Repository and converted to the pipeline's CSV format
([`docs/reproduce/xmtc.md`](../reproduce/xmtc.md) shows the conversion for EURLex-4K and Wiki10-31K).

## Results

None at full scale. The sample-scale run is a plumbing test: its 150 labels are the most frequent, so it says nothing
about PLANT on a 2.8M-label space.
