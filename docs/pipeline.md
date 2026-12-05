# How the pipeline works

PLANT gives an LLM-based classifier a better start. In label-attention classifiers every label has its own query
vector, and that query attends over the document's tokens. Normally the queries start random, and only the
classification loss teaches them where to look; a rare label sees too few examples to learn that. PLANT first trains
each label's attention as a **ranker**: for every label, the attention learns to rank the document's tokens by how
informative they are about the label (their mutual information gain, MIG, computed on the training set). Then the
classifier is fine-tuned as usual, starting from those planted queries.

This page describes the current version of the code, which keeps evolving.

The paper describes two stages: **Stage 1, planting** (learning-to-rank) and **Stage 2, fine-tuning**. The code runs
five, because it also trains the comparison and prepares the rankings:

| Code stage | Paper | Script (through its wrapper in `scripts/launches/`) | What it does |
|---|---|---|---|
| 1 | setup | `finetune_llm.py` (`launchLLM`) | Adapts the base LLM to the domain with LoRA: causal language modelling on the training notes. |
| 2 | the baseline | `multilabel_classify.py --task=multilabel-classify` (`launchmultilabelclas`) | Trains a label-attention classifier on the Stage 1 model, attention starting random. Writes `labels_partition.json` (the label space and its frequency buckets). |
| 3 | the ranking target | `bootl2r.py` (`launch_l2rboot`) | Computes MIG between tokens and labels on the training notes and ranks the tokens for every label. `build_mig_override.py` gives rare and unseen codes the MIG of their ICD-prefix neighbours. |
| 4 | **Stage 1: PLANT** | `learning2rank.py` (`launch_l2r_training`) | Plants the label attention: trains the label queries (and LoRA) so that each label's attention scores rank the tokens as Stage 3 does. |
| 5 | **Stage 2: fine-tune** | `multilabel_classify.py --task=multilabel-plantclassify` (`launchmultilabelclas`) | The Stage 2 classifier, with its attention started from Stage 4. |

Stages 2 and 5 share the backbone, the data, the label space and the training settings. Their attention differs in
how it starts and in its form: Stage 2's is an 8-head `nn.MultiheadAttention` with its own projections and random
label queries; Stage 5's is one dot-product head whose label queries (and LoRA) come from Stage 4
([`docs/design-paths/plant.md`](design-paths/plant.md)). `scripts/setup_plant_names.sh` derives every stage's output directory from
the dataset name and the base model, so the five commands stay consistent; `scripts/run_codiesp.sh` runs them all.

```mermaid
flowchart LR
  N[training notes] --> S1[Stage 1<br/>LoRA LM]
  S1 --> S2[Stage 2<br/>baseline classifier<br/>attention starts random]
  N --> S3[Stage 3<br/>MIG table<br/>token ranking per label]
  S3 --> S4[Stage 4<br/>plant the attention<br/>learning-to-rank]
  S4 --> S5[Stage 5<br/>PLANT classifier<br/>attention starts planted]
  S2 -. same head, data, settings .- S5
```

## Concepts and the code that implements them

| Concept | Where | Notes |
|---|---|---|
| Chunking a long note | `chunk_text` in `scripts/multilabel_classify.py` | 512-token windows with a 10-token overlap; every chunk carries all of its note's codes |
| Label attention (one query per label) | `define_model` → `MultilabelICDClassifier` in `scripts/multilabel_classify.py` | `label_embeddings` are the queries; `nn.MultiheadAttention` over the LLM's last hidden states |
| Readout | `readout` in `scripts/multilabel_classify.py` | per-label `boost_mul` and `boost_add`, pooling, the linear classifier |
| Mutual information gain | `MutualInfoGain` in `xcube/l2r/data/info_gain.py` (`joint_pmf`, `compute`); driven by `get_info` in `scripts/bootl2r.py` | token presence vs label presence over the training notes |
| Neighbour MIG for rare and unseen codes | `scripts/build_mig_override.py` | ICD-prefix neighbours' training notes; blending `n/(n+1)` of a code's own column ([design path](design-paths/plant.md)) |
| Ranking target (graded relevance) | `quantize_l2r_data` in `scripts/learning2rank.py` | MIG turned into graded relevance per (token, label) |
| The planted attention score | `LTRModel.forward` in `xcube/l2r/models/core.py` | s(label, token) = the label's query · the token's hidden state |
| **The planting loss** (listwise) | `chunked_approxNDCG_loss` / `fixed_approxNDCG_loss` in `xcube/l2r/models/core.py` | Stage 4 of the LLM pipeline minimises approxNDCG (Qin et al., 2010): a smooth approximation of nDCG over each label's token ranking, alpha 10 |
| The planting loss (pairwise) | `rank_loss3` in `xcube/l2r/gradients.py` | each token pair weighted by the change in nDCG if the two swapped (σ = 0.5); the planting loss of the xcube pipeline (`scripts/train_l2r.py` via `xcube/l2r/learner.py`) |
| Planted start of the classifier | `MultilabelICDPlantClassifier` in `scripts/multilabel_classify.py` | the label queries and LoRA come from Stage 4's output |
| Fine-tuning loss (Stages 2 and 5) | `ranking_loss` in `scripts/multilabel_classify.py` (→ `fixed_approxNDCG_loss`) | approxNDCG over each chunk's labels, the same for the baseline and for PLANT |
| Head and readout variants (redesign) | `PLANT_HEAD`, `PLANT_BASE_HEAD` in `scripts/multilabel_classify.py` | [design paths](design-paths/README.md) |
| Description head (PLANT-D) | `DescriptionEvidence` in `scripts/multilabel_classify.py`; `scripts/build_desc_keys.py`; `scripts/posthoc_runs.py` | [design path](design-paths/plant-d.md) |
| Several GPUs (DeepSeek-V3) | `scripts/plant_devices.py` | placement helper used by Stages 1, 2, 4 and 5 ([design path](design-paths/deepseek-v3.md)) |

**The losses.** Planting optimises nDCG over each label's ranking of the tokens. The repository has it in two forms:
the pairwise one (`rank_loss3`: each token pair weighted by the change in nDCG if the two swapped), which plants the
xcube pipeline, and its listwise smooth approximation, approxNDCG, which plants the LLM pipeline in Stage 4. The
classifiers of Stages 2 and 5 are then fine-tuned with approxNDCG over each chunk's labels, so the baseline and PLANT
share one training objective.

## Two pipelines

| Pipeline | Scripts | Used for |
|---|---|---|
| **LLM pipeline** (Stages 1-5 above) | `finetune_llm.py`, `multilabel_classify.py`, `bootl2r.py`, `learning2rank.py` | LLM backbones (Phi-3, Mistral, Llama, Qwen3, DeepSeek-V3), CodiEsp, EURLEX57K, PLANT-D, every redesign path |
| **Earlier xcube/fastai pipeline** | `train_lm.py`, `train_l2r.py`, `train.py`, `train_mimic3_rare50.py` with the `xcube` library | the first implementation of PLANT, kept runnable: the data-efficiency and few-shot configs in [`experiments/paper/`](../experiments/paper/README.md) |

## Outputs

Every stage writes its output directory under `<BASE>/<DATASET>/`, named by `setup_plant_names.sh`, for example
`tmp_codiesp/CODIESP/codiesp_icd10_plantclassify_mistral7b/`. Stages 2 and 5 save `test_metrics.json` and their dev
and test predictions (`preds_{dev,test}_{logits,labels,note_ids}.npy`), which every evaluation script reads. Nothing is
pushed anywhere unless you drop `--skip_push_to_hub`.
