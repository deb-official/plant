# PLANT on EURLex-4K and Wiki10-31K

Two public extreme multi-label datasets: EURLex-4K (EU legal documents, EUROVOC labels) and Wiki10-31K (Wikipedia
articles, tags). This page prepares them and runs the LLM pipeline on the subsets of RQ5 (Table 4 left, Table 15,
App. H.1): 600 documents and 150 labels each, with Mistral-7B, Llama-3.1-8B and Phi-3-small-8k. The configs are
`experiments/paper/configs/eurlex4k_sample_llm.env` and `wiki10_31k_sample_llm.env`. The same runner takes the full
datasets too (section 6).

## 1. Download

Get both datasets from the [Extreme Classification Repository](http://manikvarma.org/downloads/XC/XMLRepository.html),
in their raw-text version (not the bag-of-words features): one document per line in a text file, its labels,
separated by spaces, on the same line of a labels file. The earlier pipeline's folders held these files:

| Dataset | Files |
|---|---|
| EURLex-4K | `train_texts.txt`, `train_labels.txt`, `test_texts.txt`, `test_labels.txt` (also `train.txt`, `test.txt`, not used) |
| Wiki10-31K | `train_raw_texts.txt`, `train_labels.txt`, `test_raw_texts.txt`, `test_labels.txt` |

Put them in the folders that `untar_xxx` resolves (`xcube/data/external.py`; the names are case-sensitive, and nothing
is downloaded for them):

| Name | Folder |
|---|---|
| `XURLs.EURLEX_4K` | `~/.xcube/data/Eurlex-4k/` (or `$XCUBE_HOME/data/Eurlex-4k/`) |
| `XURLs.WIKI10_31K` | `~/.xcube/data/Wiki10-31K/` |

Create `~/.xcube/archive/` once as well (the runners do): while it is missing, the first lookup fails even when the
data folder exists.

## 2. Convert to CSV

`scripts/create_csv_from_txt.py` writes one row per document with `text`, `labels` and `is_valid` (`False` for the
training lines, `True` for the test lines). It joins each document's labels with `,`, but the stages split labels on
`;`, so re-join them afterwards (this assumes no label contains a comma). The stages read `<name>_full.csv`, hence the
link.

```bash
cd scripts
D=~/.xcube/data/Eurlex-4k
python3 create_csv_from_txt.py --train_text_file $D/train_texts.txt --train_labels_file $D/train_labels.txt \
    --test_text_file $D/test_texts.txt --test_labels_file $D/test_labels.txt --output_file $D/eurlex-4k.csv
python3 - $D/eurlex-4k.csv <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df["labels"] = df["labels"].str.replace(",", ";", regex=False); df.to_csv(sys.argv[1], index=False)
PY
ln -sf eurlex-4k.csv $D/eurlex-4k_full.csv

D=~/.xcube/data/Wiki10-31K
python3 create_csv_from_txt.py --train_text_file $D/train_raw_texts.txt --train_labels_file $D/train_labels.txt \
    --test_text_file $D/test_raw_texts.txt --test_labels_file $D/test_labels.txt --output_file $D/wiki10-31k.csv
python3 - $D/wiki10-31k.csv <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df["labels"] = df["labels"].str.replace(",", ";", regex=False); df.to_csv(sys.argv[1], index=False)
PY
ln -sf wiki10-31k.csv $D/wiki10-31k_full.csv
```

Expect the counts of the earlier pipeline's CSVs: EURLex-4K 19,314 documents (15,449 train, 3,865 test), 3,956 labels,
a median of 6 labels per document; Wiki10-31K 20,762 documents (14,146 train, 6,616 test), 30,938 labels, a median of
19. Table 9 of the paper gives the same document and label counts, and 5.30 and 18.64 labels per document on average.

## 3. Build the RQ5 subsets

Each subset keeps the 150 most frequent labels and samples 600 documents that carry them, with a fixed seed, holding
out 10% for evaluation: 540 training and 60 test documents (App. H.1). The median number of labels per document falls
to 3 (EURLex-4K) and 6 (Wiki10-31K). They are built with [`scripts/create_amazon3m_sample.py`](../../scripts/create_amazon3m_sample.py) (written for
Amazon-3M, and generic: it fixes the label vocabulary to the most frequent labels first, then samples rows), from `scripts/`:

```bash
python3 create_amazon3m_sample.py --source_url=XURLs.EURLEX_4K --csv_name=eurlex-4k \
    --output_name=eurlex-4k-sample_full --top_k_labels=150 --target_rows=600 --valid_frac=0.10
python3 create_amazon3m_sample.py --source_url=XURLs.WIKI10_31K --csv_name=wiki10-31k \
    --output_name=wiki10-31k-sample_full --top_k_labels=150 --target_rows=600 --valid_frac=0.10
```

They write `eurlex-4k-sample_full.csv` and `wiki10-31k-sample_full.csv` next to the full CSVs, with `text`, `labels`
and `is_valid` and no `split` column. Every stage therefore uses the two-way behaviour: Stages 1 and 3 read the 540
`is_valid == False` rows, and Stages 2, 4 and 5 train on them and evaluate on the 60 others after every epoch, keeping
the epoch with the best `precision_at_25` (Stages 2 and 5) or `ndcg@25` (Stage 4).

## 4. Run

From `experiments/paper/`, after installing the package ([README](../../README.md#install)):

```bash
CONFIG=configs/eurlex4k_sample_llm.env ./run_llm_pipeline.sh       # Stages 1-5 for each of the three backbones
CONFIG=configs/wiki10_31k_sample_llm.env ./run_llm_pipeline.sh
CONFIG=configs/wiki10_31k_sample_llm.env MODEL=meta-llama/Llama-3.1-8B-Instruct ./run_llm_pipeline.sh   # one backbone
DRYRUN=1 CONFIG=configs/eurlex4k_sample_llm.env ./run_llm_pipeline.sh                                    # the commands
```

EURLex-4K runs every stage for 1 epoch, Wiki10-31K runs Stages 2, 4 and 5 for 3 (App. H.1). Llama-3.1-8B is gated on
Hugging Face (`huggingface-cli login` or `HF_TOKEN`). Phi-3-small-8k needs
`pip install flash-attn --no-build-isolation`, and an Ampere or newer GPU. App. H.1's other two Wiki10-31K runs, with
Mistral-7B, are in the [commands](../../experiments/paper/README.md#commands) of `experiments/paper`.

## 5. Published values, for reference

Table 15 of the paper (single runs, 60 test documents each). FT is the baseline (Stage 2), PLANT is Stage 5. The keys
are those of the stages' evaluation metrics, logged in `$OUT_BASE/logs/` after every epoch (the Trainer prefixes them
with `eval_`).

| Dataset | Metric | Key | Mistral-7B FT | PLANT | Llama-3.1-8B FT | PLANT | Phi-3-small FT | PLANT |
|---|---|---|---|---|---|---|---|---|
| EURLex-4K | P@25 | `precision_at_25` | 0.0323 | 0.0465 | 0.0385 | 0.0540 | 0.0308 | 0.0428 |
| | R@25 | `recall_at_25` | 0.3164 | 0.4850 | 0.3805 | 0.5401 | 0.2906 | 0.3900 |
| | PSP@25 | `psp_at_25` | 0.2617 | 0.4254 | 0.3189 | 0.4952 | 0.2463 | 0.3968 |
| | F1 (micro) | `f1_micro` | 0.0352 | 0.0623 | 0.0272 | 0.0531 | 0.0348 | 0.1084 |
| Wiki10-31K | P@5 | `precision_at_5` | 0.3988 | 0.5988 | 0.4065 | 0.5801 | 0.0591 | 0.4711 |
| | P@25 | `precision_at_25` | 0.1463 | 0.1908 | 0.1502 | 0.1938 | 0.0394 | 0.1545 |
| | R@25 | `recall_at_25` | 0.5753 | 0.7722 | 0.6252 | 0.7862 | 0.1272 | 0.6466 |
| | PSP@25 | `psp_at_25` | 0.5228 | 0.6748 | 0.4651 | 0.6861 | 0.1674 | 0.4954 |
| | F1 (micro) | `f1_micro` | 0.0927 | 0.5087 | 0.3502 | 0.4277 | 0.0824 | 0.1500 |
| | F1 (macro) | `f1_macro` | 0.0763 | 0.2079 | 0.0196 | 0.2184 | 0.0720 | 0.0726 |

App. H.1, Wiki10-31K with Mistral-7B: with 1 epoch per stage, PLANT trailed the baseline (P@5 0.4674 against 0.4879,
P@25 0.1607 against 0.1679, R@25 0.6630 against 0.6874, PSP@25 0.5248 against 0.5598). With only Stage 4 at 3 epochs,
PLANT's P@5 was 0.4698 against 0.5351 for the 1-epoch baseline.

## 6. The full datasets

`run_llm_pipeline.sh` runs on the full CSVs as well: `SET="DATASET_BASE=eurlex-4k"` or
`SET="DATASET_BASE=wiki10-31k"` with the matching config, an `OUT_BASE` of its own, and the epochs sized for the full data.

`scripts/run_wiki10_llama_fullscale.sh` is a ready-made full-scale run: the five stages on the full Wiki10-31K with
Llama-3.1-8B (`--rare_threshold=3`, Stages 2, 4 and 5 at 3 epochs). It does not pass `--skip_push_to_hub`: it chains
the stages through the Hugging Face Hub, so set `HF_USERNAME` to your account before running it.
