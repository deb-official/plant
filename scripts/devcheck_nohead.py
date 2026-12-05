#!/usr/bin/env python3
"""Dev note-level R-precision on all labels (ties at random in expectation) of the stored Stage 2 / Stage 5 outputs
WITHOUT the description head, computed exactly as posthoc_eurlex.py's dev_rp, so that it sits beside the gamma 0.5 / 1
dev numbers in posthoc.json. Post hoc: asked after the test results (2026-11-27), to check on dev which variant each
model would get if "no head" had been among the choices.

    python3 devcheck_nohead.py --csv CSV BASE [BASE ...]
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trainer_rows import trainer_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--root", default="EURLEX57K")
ap.add_argument("bases", nargs="+")
args = ap.parse_args()

df = pd.read_csv(args.csv)
rows_of_note = trainer_rows(args.csv)
classes = json.load(open(os.path.join(args.bases[0], args.root, "labels_partition.json")))["classes"]
# from here to dev_rp: as in posthoc_eurlex.py
col = {c: j for j, c in enumerate(classes)}
train_freq = Counter(c for x in df[df.split == "train"]["labels"].astype(str) for c in x.split(";"))
dev = df[df.split == "dev"]
dev_codes = {c for x in dev["labels"].astype(str) for c in x.split(";")}
all_cols = np.array(sorted(col[c] for c in set(train_freq) | dev_codes if c in col))
DEV_POS = {int(r): i for i, r in enumerate(dev.index)}
Ydev = np.zeros((len(dev), len(classes)), np.uint8)
for i, x in enumerate(dev["labels"].astype(str)):
    Ydev[i, [col[c] for c in x.split(";")]] = 1


def one(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def dev_rp(chunk_scores, rows):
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


out = {"baseline": [], "plant": []}
for base in args.bases:
    root = os.path.join(base, args.root)
    assert json.load(open(os.path.join(root, "labels_partition.json")))["classes"] == classes, f"{base}: label order"
    for slot, pat in (("baseline", "*_classify_*"), ("plant", "*_plantclassify_*")):
        d = one(os.path.join(root, pat))
        lg = np.load(os.path.join(d, "preds_dev_logits.npy")).astype(np.float32)
        rows = rows_of_note[np.load(os.path.join(d, "preds_dev_note_ids.npy"))]
        assert (df.loc[rows, "split"] == "dev").all(), f"{d}: dev chunks map onto rows of another split"
        out[slot].append(dev_rp(lg, rows))
print(json.dumps({k: {"per_run": v, "mean": float(np.mean(v))} for k, v in out.items()}, indent=1))
