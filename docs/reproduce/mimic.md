# PLANT on MIMIC-III and MIMIC-IV (credentialed access)

MIMIC-III and MIMIC-IV are open only to credentialed PhysioNet users, and you may not redistribute them or anything
derived from them: the CSVs, the subsets, the MIG tables, the models and their predictions. This code never downloads
them. This page builds the CSVs the scripts read, puts them where each script looks, and runs PLANT on them.

What you can run on MIMIC with this repository:

| What | Dataset | How |
|---|---|---|
| The current LLM pipeline (Stages 1-5), any backbone | full MIMIC-IV or MIMIC-III | section 7 |
| RQ6: baseline, PLANT and a training-free LLM on rare-heavy data | MIMIC-IV-few | `mimic4_few_llm.env`, `mimic4_few_train_free.env` |
| Data efficiency (earlier xcube pipeline) | MIMIC-IV and MIMIC-III training subsets | `mimic4_data_efficiency_xcube.env`, `mimic3_data_efficiency_xcube.env` |
| Few-shot and rare codes (earlier xcube pipeline) | MIMIC-III-few, MIMIC-III-rare50 | `mimic3_few_xcube.env`, `mimic3_rare50_xcube.env` |

The configs are in [`experiments/paper/configs/`](../../experiments/paper/README.md).

## 1. Get access

Create a [PhysioNet](https://physionet.org) account, complete the CITI "Data or Specimens Only Research" course, and
apply for credentialed access. Once approved, sign the data use agreement on each project page:
[MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/),
[MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/) and
[MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/).

## 2. Download

With your PhysioNet username:

```bash
wget -r -N -c -np --user <physionet-user> --ask-password https://physionet.org/files/mimiciv/2.2/hosp/
wget -r -N -c -np --user <physionet-user> --ask-password https://physionet.org/files/mimic-iv-note/2.2/note/
wget -r -N -c -np --user <physionet-user> --ask-password https://physionet.org/files/mimiciii/1.4/
```

## 3. Build the splits

Use the preprocessing of Edin et al. (2023),
[medical-coding-reproducibility](https://github.com/JoakimEdin/medical-coding-reproducibility). It defines the
patient-based MIMIC-IV ICD-10 split used in the paper and reproduces Mullenbach et al.'s MIMIC-III splits:

```bash
git clone https://github.com/JoakimEdin/medical-coding-reproducibility.git
cd medical-coding-reproducibility
conda create -n coding python=3.10 && conda activate coding && pip install -e .
# set DOWNLOAD_DIRECTORY_MIMICIV, DOWNLOAD_DIRECTORY_MIMICIV_NOTE and
# DOWNLOAD_DIRECTORY_MIMICIII in src/settings.py to the folders from step 2, then:
python prepare_data/prepare_mimiciv.py              # MIMIC-IV ICD-9 and ICD-10
python prepare_data/prepare_mimiciii_mullenbach.py  # MIMIC-III full and top-50
```

For each dataset their scripts write a table of the notes, with their codes, and a table of the split each note
belongs to. Section 4 turns them into one CSV.

## 4. Convert to the CSVs the scripts read

One CSV row per note, codes joined by `;` in `labels`. What each family of scripts reads:

| Scripts | Columns | Rows they use |
|---|---|---|
| LLM pipeline: `finetune_llm.py`, `multilabel_classify.py`, `bootl2r.py`, `learning2rank.py` | `text`, `labels`, `split`, `is_valid`, by name | `split == "train"` for Stages 1 and 3. When `split` has `dev` or `val` rows, Stages 2, 4 and 5 train on `train`, keep the best epoch on dev and score `test` once. Without `split`: `is_valid` decides ([`docs/protocol.md`](../protocol.md)) |
| `train.py`, `train_mimic3_rare50.py`, MIMIC-III files (name contains `mimic3`) | 7 columns **by position**: `subject_id, hadm_id, text, labels, length, is_valid, split` | train on `is_valid == False`, keep the best epoch on `is_valid == True` and report on it; `train_mimic3_rare50.py` tunes its F1 thresholds on the `dev` (or `val`) rows |
| `train.py`, other files (MIMIC-IV) | `subject_id`, `_id`, `text`, `labels`, `num_targets` (integer), `is_valid`, `split`, by name | as above |
| `splits.py` | the columns of `--usecols` | samples N of the `is_valid == False` rows, keeps every `is_valid == True` row |
| `train_lm.py` | `text`, `labels` | the text of every row; fastai's `RandomSplitter` holds out 10% for the language model's own validation |
| `create_mimic4_few.py` | `note_id`, `labels`, `split` (and keeps every column) | code frequencies count `split == "train"` |
| `create_mimic_few.py` | `labels`, `split`, `is_valid` | the codes of `is_valid == True` rows seen 1 to 5 times in `split == "train"` |

**MIMIC-IV (ICD-10).** The earlier pipeline's `mimic4_icd10_full.csv` had 15 columns: `note_id, subject_id, _id,
note_type, note_seq, charttime, storetime, text, icd10_proc, icd10_diag, labels, num_words, num_targets, split,
is_valid`, with lower-cased text. `is_valid` was `True` for the `test` rows only; the `val` rows had `False`. To build
it, join Edin et al.'s MIMIC-IV ICD-10 notes table with its split table on the admission id, write the codes joined by
`;` as `labels`, and add `is_valid`. For example, with the two paths set to the tables their `prepare_mimiciv.py` wrote
(the snippet assumes their column names `_id`, `target` and `split`; check them in your copy):

```python
import os
import pandas as pd

notes = pd.read_feather("<notes table of mimiciv_icd10>.feather")   # one row per note
split = pd.read_feather("<split table of mimiciv_icd10>.feather")   # columns _id, split
df = notes.merge(split, on="_id").rename(columns={"target": "labels"})
df["labels"] = df["labels"].map(";".join)
df["is_valid"] = df["split"] == "test"
out = os.path.expanduser("~/.xcube/data/mimic4_demo/mimic4_icd10_full.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
df.to_csv(out, index=False)
```

**MIMIC-III (ICD-9).** `mimic3-9k_full.csv` needs the 7 columns above in that order, since `train.py` and
`train_mimic3_rare50.py` rename them by position: the admission id as `hadm_id`, the codes joined by `;` as `labels`,
and an integer `length` (read but not used; the word count will do). The earlier CSVs used `train`, `dev` and `test`
in `split`, and `dev` rows had `is_valid == False`.

Expected counts (Table 8 of the paper): MIMIC-IV 122,279 notes, 65,659 patients, 7,942 codes, train / val / test
72.9 / 10.9 / 16.2%; MIMIC-III 52,723 notes, 41,126 patients, 8,929 codes, 90.5 / 3.1 / 6.4%. The earlier pipeline's
MIMIC-IV CSV split 89,099 / 13,378 / 19,802 notes, with 7,939 codes in its training rows.

## 5. Where the files go

`untar_xxx(XURLs.<NAME>)` returns `$XCUBE_HOME/data/<folder>/` (default `~/.xcube/data/<folder>/`), the folder being the
dataset's archive name without its extensions (`xcube/data/external.py`). For these names nothing is downloaded: the
folder must exist. Create `$XCUBE_HOME/archive/` once as well (the runners do): while it is missing, the first lookup
fails even when the data folder exists.

| Name | Folder | Files read there |
|---|---|---|
| `XURLs.MIMIC4_DEMO` | `mimic4_demo/` | `mimic4_icd10_full.csv`; `mimic4_icd10_few.csv` and `mimic4_icd10_few_codes.txt` (written by `create_mimic4_few.py`); `mimic4_icd10_few_full.csv`, a link to `mimic4_icd10_few.csv` (the LLM stages read `<name>_full.csv`) |
| `XURLs.MIMIC4` | `mimic4/` | `mimic4_icd10_full.csv` (`splits.py`, `train_lm.py`); `mimic4_icd10_<N>.csv` (written by `splits.py`); `mimic4_icd10_dls_lm_vocab.pkl`; `mimic4_icd10_lm_finetuned.pth` and `mimic4_icd10_lm_decoder.pth`, unless they are in `<OUT_BASE>/tmp/models/` |
| `XURLs.MIMIC4_L2R` | `mimic4_l2r/` | `mimic4_icd10_tok_lbl.ft` (`train_l2r.py`); `mimic4_icd10_tok_lbl_info.pkl`, `mimic4_icd10_p_L.pkl` (`train.py`, PLANT arm) |
| `XURLs.MIMIC3` | `mimic3/` | `mimic3-9k_full.csv` (`splits.py`); `mimic3-9k_<N>.csv`; `mimic3-9k_dls_lm_vocab.pkl`, `mimic3-9k_lm_finetuned.pth`, `mimic3-9k_lm_decoder.pth` |
| `XURLs.MIMIC3_DEMO` | `mimic3_demo/` | `mimic3-9k_full.csv`, `mimic3-9k_few.csv`, `mimic3-9k_rare50.csv`, and the same three `mimic3-9k_lm` files |
| `XURLs.MIMIC3_L2R` | `mimic3_l2r/` | `mimic3-9k_tok_lbl.ft`, `mimic3-9k_tok_lbl_info.pkl`, `mimic3-9k_p_L.pkl` |
| `XURLs.MIMIC3_L2R_DEMO` | `mimic3_l2r_demo/` | `mimic3-9k_tok_lbl_info.pkl`, `mimic3-9k_p_L.pkl` (read by `launch_mimic3_rare`'s runs) |

The MIMIC-III subsets read `mimic3/`, while the MIMIC-III-few and -rare50 runs read `mimic3_demo/`, as the launch files
did. `train.py` links the language-model and learning-to-rank files into `<OUT_BASE>/tmp/models/` when they are not
there yet, and reads them from there. A dry run lists every file a config reads:
`DRYRUN=1 CONFIG=... ./run_xcube_pipeline.sh | grep needs`.

## 6. Build the derived datasets and inputs

```bash
cd scripts
```

**MIMIC-IV-few** (RQ6): 800 notes that carry at least one of the 203 codes seen 3 to 7 times in training, each with all
of its codes.

```bash
python3 create_mimic4_few.py
ln -sf mimic4_icd10_few.csv ~/.xcube/data/mimic4_demo/mimic4_icd10_few_full.csv
```

The output is deterministic. Expect:

```
Unique codes in training split: 7939
Selected 203 target codes with train freq in [3, 7]
Notes with >=1 target code: 2134 / 122279  (label_scope=all)
Capped to 800 notes (--max_notes=800, --seed=42)
Target codes still represented: 202 / 203
train    516
test     167
val      117
```

The result has 3,343 labels; by training frequency, 358 are never seen, 2,710 seen 1 to 7 times and 275 seen 8 or
more times (App. H.2).

**The data-efficiency subsets** are the `split` step of `run_xcube_pipeline.sh` (`splits.py`): for each size N it
samples N of the `is_valid == False` rows with `random_state=88`, adds every `is_valid == True` row, and writes
`mimic4_icd10_<N>.csv` to `mimic4/` (or `mimic3-9k_<N>.csv` to `mimic3/`).

**MIMIC-III-few**: the codes of the test rows seen 1 to 5 times in training; the notes that carry one, each keeping only
those codes. The paper's MIMIC-III-few has 685 codes (App. C).

```bash
python3 create_mimic_few.py --label_delim ";" \
    --input_file ~/.xcube/data/mimic3_demo/mimic3-9k_full.csv \
    --output_file ~/.xcube/data/mimic3_demo/mimic3-9k_few_codes.csv     # any name: the codes, with their test-row counts
```

It writes `mimic3-9k_few.csv` next to its input. `--label_delim ";"` is needed: the script's default is `,`.

**MIMIC-III-rare50** is the split of Yang et al. (2022, KEPT), 50 rare codes. Take the split from their release and
write it as `mimic3-9k_rare50.csv`, with the same 7 columns. (`create_rarelbs.py` builds a different subset, the k
rarest training codes.)

**The xcube language model** (MIMIC-IV): the `lm` step trains it with `train_lm.py`. It writes
`<OUT_BASE>/tmp/models/mimic4_icd10_lm_finetuned.pth` and `mimic4_icd10_lm_decoder.pth`, where `train.py` finds them,
and the vocabulary `<OUT_BASE>/tmp/mimic4_icd10_full_dls_lm_vocab.pkl`, which `train.py` reads as
`mimic4/mimic4_icd10_dls_lm_vocab.pkl`. Copy it there:

```bash
cp ../tmp/mimic4_icd10_full_dls_lm_vocab.pkl ~/.xcube/data/mimic4/mimic4_icd10_dls_lm_vocab.pkl
```

The MIMIC-III configs read a MIMIC-III language model (`mimic3-9k_lm_*`) and have no `lm` step of their own: train
it with `train_lm.py` on the MIMIC-III CSV, as the MIMIC-IV config's `lm` step does.

**The xcube MIG files** (`<prefix>_tok_lbl.ft`, `<prefix>_tok_lbl_info.pkl`, `<prefix>_p_L.pkl`, with prefix
`mimic4_icd10` or `mimic3-9k`) hold the mutual information between the xcube vocabulary's tokens and the codes. They
come from that pipeline's original tooling, which is not part of this version. `train.py` maps their tokens onto its
own vocabulary, so the LLM pipeline's Stage 3 output, computed on an LLM tokenizer's tokens, does not replace them.
The LLM pipeline needs none of these files.

**The learning-to-rank model**: the `l2r` step (`train_l2r.py`) reads `<prefix>_tok_lbl.ft` and writes
`<OUT_BASE>/tmp/models/mimic4_icd10_l2r_lin_lambdarank.pth` (MIMIC-IV) or `mimic3-9k_l2r_new_lin_lambdarank.pth`
(MIMIC-III).

## 7. Run

Install the package first (`pip install -e .`, [README](../../README.md#install)). Everything below runs from
`experiments/paper/`.

**The current pipeline on the full datasets.** `run_llm_pipeline.sh` runs Stages 1 to 5 on any CSV of section 4. For
the full MIMIC-IV CSV, start from the MIMIC-IV-few config and point it at the full data:

```bash
CONFIG=configs/mimic4_few_llm.env SET="DATASET_BASE=mimic4_icd10" OUT_BASE=../tmp_mimic4 \
    MODEL=mistralai/Mistral-7B-Instruct-v0.3 ./run_llm_pipeline.sh
```

For MIMIC-III, use `SET="SOURCE_URL=XURLs.MIMIC3 DATASET_BASE=mimic3-9k"`. The config's epochs and learning rates
were set for 800 notes: size them for the full data with further `SET` entries (`CLS_EPOCHS`, `S4_EPOCHS`, `CLS_LR`,
...), and keep Stage 3's `S3_MAX_LENGTH=11776`, which covers whole discharge summaries. Add `DRYRUN=1` to see every
command first. Scoring by code group works as on CodiEsp ([`docs/protocol.md`](../protocol.md)).

**The paper-era configs** (all commands are in the [README](../../experiments/paper/README.md#commands) of
`experiments/paper`):

```bash
CONFIG=configs/mimic4_few_llm.env ./run_llm_pipeline.sh              # RQ6: Stages 1-5, three backbones
CONFIG=configs/mimic4_few_train_free.env ./run_train_free.sh         # RQ6: TF-0 and TF-2, two backbones
CONFIG=configs/mimic4_data_efficiency_xcube.env ./run_xcube_pipeline.sh
CONFIG=configs/mimic3_data_efficiency_xcube.env ./run_xcube_pipeline.sh
CONFIG=configs/mimic3_few_xcube.env ./run_xcube_pipeline.sh
CONFIG=configs/mimic3_rare50_xcube.env KEYS=rare50 ./run_xcube_pipeline.sh
```

The training-free LLM also needs `pip install -U "jinja2>=3.1"`, and on first use it downloads the ICD-10 code titles from PhysioNet's open-access
MIMIC-IV demo. Llama-3.1-8B is gated on Hugging Face (`huggingface-cli login` or `HF_TOKEN`); Phi-3-small-8k needs
`pip install flash-attn --no-build-isolation`.

**The protocol of these runs.** The LLM pipeline reads the `split` column. On MIMIC-IV-few, Stages 1 and 3 read the
516 `train` rows; Stages 2, 4 and 5 train on `train` and keep their best epoch on the 117 `val` rows (Stages 2 and 5
by `few_recall_at_5`, Stage 4 by `ndcg@25`); Stages 2 and 5 then score the 167 `test` rows once; and the frequency
buckets count `train` only. This is the current protocol ([`docs/protocol.md`](../protocol.md)), stricter than the
two-way one of the published runs, which a CSV without a `split` column still gets: train on `is_valid == False`,
evaluate on `is_valid == True`. The xcube scripts use the two-way split: they train on `is_valid == False` and keep and
report the best epoch on `is_valid == True`.

The published values, for reference, are in the
[README](../../experiments/paper/README.md#published-values-for-reference) of `experiments/paper`.

## 8. Keep it private

Keep the CSVs, the subsets, the MIG files, the models, the logs and predictions, and the training-free cache (phrases
taken from the notes) inside your credentialed environment. None of them may be shared or committed. Two files land
outside the git-ignored output folders: `train_mimic3_rare50.py --infer 1` writes `macro_f1_plot.png` and
`macro_f1_plot.txt` (codes, their counts and F1) to `scripts/`, and `scripts/run_train_free_baseline.sh` caches in
`scripts/train_free_cache/` (the runner in `experiments/paper` uses `$OUT_BASE/train_free_cache` instead).
