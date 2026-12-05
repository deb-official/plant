#!/usr/bin/env python3
"""PLANT-D on EURLEX57K, inference-time form: the description head applied to stored Stage 2 / Stage 5 logits (CPU).

    python3 posthoc_eurlex.py --csv CSV --labels eurovoc_labels.tsv --tokenizer TOK --out OUT --run NAME BASE [--run ...]

For every chunk, the head of multilabel_classify.py (DescriptionEvidence, exact match, evaluation mode) with the rule
fixed in the PLANT-D design and used on CodiEsp:

    logit'_c = mu + lam_c * (logit_c - mu) + gamma * sd * E_c,   lam_c = n_c / (n_c + 1)

mu, sd: the chunk's mean and standard deviation over all labels; n_c: the label's number of training documents;
E: the description evidence of the chunk's document (build_desc_keys.py with the EUROVOC titles as descriptions:
IDF over the training documents, content tokens, s_D). gamma is 1 or 0.5, chosen separately for PLANT and for the
baseline by note-level R-precision on all labels on DEV, mean over the runs (a tie goes to 1); test is not read for
the choice. Writes, per run:
  OUT/<NAME>/EURLEX57K/           PLANT-D (Stage 5 slot) and baseline-D (Stage 2 slot), for eval_eurlex_rq6.py
  OUT/<NAME>_vs_plant/EURLEX57K/  PLANT-D in the Stage 5 slot, the stored PLANT in the Stage 2 slot, so that the
                                  evaluation's "PLANT - baseline" reads as PLANT-D - PLANT
and OUT/posthoc.json (keys summary, the dev choice of gamma). Chunks are mapped to documents through the trainer's
row order (trainer_rows.py); labels and note ids are copied unchanged.
"""
import argparse
import glob
import json
import os
import shutil
import sys
from collections import Counter

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_desc_keys import build_keys, evidence, note_presence, read_descriptions  # noqa: E402
from trainer_rows import trainer_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--labels", required=True, help="eurovoc_labels.tsv (label id, title)")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--root", default="EURLEX57K")
ap.add_argument("--kappa", type=float, default=1.0)
ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "BASE"))
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
df = pd.read_csv(args.csv)
rows_of_note = trainer_rows(args.csv)
part0 = json.load(open(os.path.join(args.run[0][1], args.root, "labels_partition.json")))
classes = part0["classes"]
keys = build_keys(args.csv, classes, tok, descriptions=read_descriptions(args.labels))
n = np.asarray(keys["n_train"])
lam = (n / (n + args.kappa)).astype(np.float32)
E_row = np.zeros((len(df), len(classes)), np.float32)            # evidence per CSV row (dev and test rows only)
need = df.index[df.split.isin(["dev", "test"])].to_numpy()
E_row[need] = evidence(note_presence(df.loc[need, "text"].astype(str).tolist(), tok, keys["key_tok"]), keys)
col = {c: j for j, c in enumerate(classes)}
train_freq = Counter(c for x in df[df.split == "train"]["labels"].astype(str) for c in x.split(";"))
dev = df[df.split == "dev"]
dev_codes = {c for x in dev["labels"].astype(str) for c in x.split(";")}
all_cols = np.array(sorted(col[c] for c in set(train_freq) | dev_codes if c in col))
DEV_POS = {int(r): i for i, r in enumerate(dev.index)}
Ydev = np.zeros((len(dev), len(classes)), np.uint8)
for i, x in enumerate(dev["labels"].astype(str)):
    Ydev[i, [col[c] for c in x.split(";")]] = 1
print(json.dumps({k: keys["summary"][k] for k in ("keys", "keys_per_code", "s_D", "codes_with_own_description", "codes_without_keys")}), flush=True)


def one(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def head(d, split, gamma):
    lg = np.load(os.path.join(d, f"preds_{split}_logits.npy")).astype(np.float64)
    lb = np.load(os.path.join(d, f"preds_{split}_labels.npy")).astype(np.uint8)
    rows = rows_of_note[np.load(os.path.join(d, f"preds_{split}_note_ids.npy"))]
    assert (df.loc[rows, "split"] == split).all(), f"{d}: {split} chunks map onto rows of another split"
    for r, y in zip(rows[:50], lb[:50]):
        assert set(str(df.loc[r, "labels"]).split(";")) == {classes[j] for j in np.flatnonzero(y)}, f"{d}: labels differ"
    mu, sd = lg.mean(1, keepdims=True), lg.std(1, keepdims=True)
    return (mu + lam * (lg - mu) + gamma * sd * E_row[rows]).astype(np.float32), rows


def dev_rp(chunk_scores, rows):
    """Dev note-level R-precision on all labels, ties broken at random in expectation (the evaluation's primary metric)."""
    S = np.full((len(dev), len(classes)), -np.inf, np.float32)
    np.maximum.at(S, np.array([DEV_POS[int(r)] for r in rows]), chunk_scores)
    s, y = S[:, all_cols], Ydev[:, all_cols]
    R = y.sum(1).astype(np.int64)
    ok = R > 0
    s, y, R = s[ok], y[ok], R[ok]
    v = np.take_along_axis(-np.sort(-s, axis=1), R[:, None] - 1, 1)
    above, tie = s > v, s == v
    got = (y * above).sum(1) + (y * tie).sum(1) * (R - above.sum(1)) / np.maximum(tie.sum(1), 1)
    return float(np.mean(got / R))


runs = []
for name, base in args.run:
    root = os.path.join(base, args.root)
    assert json.load(open(os.path.join(root, "labels_partition.json")))["classes"] == classes, f"{base}: a different label order"
    runs.append((name, base, one(os.path.join(root, "*_classify_*")), one(os.path.join(root, "*_plantclassify_*"))))
choice = {}
for slot, k in (("baseline", 2), ("plant", 3)):
    score = {g: float(np.mean([dev_rp(*head(r[k], "dev", g)) for r in runs])) for g in (0.5, 1.0)}
    choice[slot] = {"dev_all_r_precision": score, "gamma": 1.0 if score[1.0] >= score[0.5] else 0.5}
print("gamma chosen on dev:", json.dumps(choice), flush=True)


def write(src_dir, dst_dir, logits_by_split):
    os.makedirs(dst_dir, exist_ok=True)
    for split in ("dev", "test"):
        np.save(os.path.join(dst_dir, f"preds_{split}_logits.npy"), logits_by_split[split])
        for f in (f"preds_{split}_labels.npy", f"preds_{split}_note_ids.npy"):
            shutil.copy2(os.path.join(src_dir, f), dst_dir)


for name, base, b_dir, p_dir in runs:
    root = os.path.join(base, args.root)
    pd_ = {s: head(p_dir, s, choice["plant"]["gamma"])[0] for s in ("dev", "test")}
    bd_ = {s: head(b_dir, s, choice["baseline"]["gamma"])[0] for s in ("dev", "test")}
    stored_p = {s: np.load(os.path.join(p_dir, f"preds_{s}_logits.npy")).astype(np.float32) for s in ("dev", "test")}
    # dir names: eurlex57k_<slot>_<what>_<run>, so that the evaluation's *_classify_* / *_plantclassify_* globs each
    # match exactly one dir (what = baselined, plantd, or storedplant for the stored PLANT in the Stage 2 slot)
    for out_name, pairs in ((name, ((b_dir, bd_, "classify", "baselined"), (p_dir, pd_, "plantclassify", "plantd"))),
                            (f"{name}_vs_plant", ((p_dir, stored_p, "classify", "storedplant"), (p_dir, pd_, "plantclassify", "plantd")))):
        o = os.path.join(args.out, out_name, args.root)
        os.makedirs(o, exist_ok=True)
        shutil.copy2(os.path.join(root, "labels_partition.json"), o)
        for src, lg, slot, what in pairs:
            write(src, os.path.join(o, f"eurlex57k_{slot}_{what}_{name}"), lg)
    print(f"{name}: wrote {args.out}/{name} and {args.out}/{name}_vs_plant", flush=True)
json.dump({"keys": keys["summary"], "kappa": args.kappa, "gamma_choice_on_dev": choice, "runs": runs},
          open(os.path.join(args.out, "posthoc.json"), "w"), indent=1, default=str)
