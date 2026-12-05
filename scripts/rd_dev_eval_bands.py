#!/usr/bin/env python3
"""Dev-only scoring for the redesign screening runs (docs/design-paths/diagnostics.md). Reads no test rows.

    python3 rd_dev_eval_bands.py --csv CSV --tools EVAL_TOOLS_DIR NAME=RUN_DIR [NAME=RUN_DIR ...] [--json OUT.json]

RUN_DIR is a Stage 2 or Stage 5 output dir holding preds_dev_{logits,labels,note_ids}.npy (and checkpoint-*/
trainer_state.json for the per-epoch dev curve). For each run it prints note-level R-precision x 100 on dev by label
group (training-document count: never seen, 1-7, 8+, all; once, 2-7), with two poolings:
  fc   each document's first chunk only (the primary pooling of README_EURLEX57K_RQ6.md's amendment)
  all  each label's maximum over the document's chunks (what the trainer's own dev metric uses)
Ties are broken at random in expectation, exactly as eval_eurlex_rq6.per_case (copied below); documents are mapped
through the trainer's own row order (trainer_rows.py from EVAL_TOOLS_DIR), and the saved labels must equal the CSV's.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--tools", required=True, help="dir with trainer_rows.py (the store's EURLEX57K tools)")
ap.add_argument("--json", default=None)
ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
args = ap.parse_args()
sys.path.insert(0, args.tools)
from trainer_rows import trainer_rows  # noqa: E402

ROWS = trainer_rows(args.csv)
df = pd.read_csv(args.csv)
sets = {s: [frozenset(c for c in x.split(";") if c) for x in df[df.split == s]["labels"].astype(str)] for s in ("train", "dev")}
train_freq = Counter(c for codes in sets["train"] for c in codes)
seen = set(train_freq)
codes_dev = set().union(*sets["dev"])
GROUPS = {"never seen": codes_dev - seen, "seen 1-7": {c for c in seen if train_freq[c] <= 7},
          "seen 8+": {c for c in seen if train_freq[c] >= 8}, "all": seen | (codes_dev - seen),
          "seen once": {c for c in seen if train_freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= train_freq[c] <= 7},
          # D1 (docs/design-paths/diagnostics.md): the 8+ band split by training frequency
          "seen 8-49": {c for c in seen if 8 <= train_freq[c] <= 49}, "seen 50-199": {c for c in seen if 50 <= train_freq[c] <= 199},
          "seen 200+": {c for c in seen if train_freq[c] >= 200}}
DEV_POS = {int(r): i for i, r in enumerate(df.index[df.split == "dev"])}
N = len(sets["dev"])


def gold(classes):
    col = {c: j for j, c in enumerate(classes)}
    Y = np.zeros((N, len(classes)), dtype=np.uint8)
    for i, codes in enumerate(sets["dev"]):
        Y[i, [col[c] for c in codes]] = 1
    return Y


def rp_random_ties(S, Y, classes, group):
    """eval_eurlex_rq6.per_case's R-precision, ties at random in expectation."""
    col = {c: j for j, c in enumerate(classes)}
    cols = np.array(sorted(col[c] for c in GROUPS[group] if c in col))
    s, y = S[:, cols], Y[:, cols]
    R = y.sum(1).astype(np.int64)
    order = np.argsort(-s, axis=1, kind="stable")
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.take_along_axis(np.take_along_axis(s, order, 1), np.maximum(R, 1)[:, None] - 1, 1)
        above, tie = s > v, s == v
        free = R - above.sum(1)
        got = (y * above).sum(1) + (y * tie).sum(1) * free / np.maximum(tie.sum(1), 1)
        rp = np.where(R > 0, got / np.maximum(R, 1), np.nan)
    return float(np.nanmean(rp) * 100), int((R > 0).sum())


def classes_of(run):
    p = os.path.join(os.path.dirname(os.path.normpath(run)), "labels_partition.json")
    return json.load(open(p))["classes"]


def dev_scores(run, classes, pooling):
    logits = np.load(os.path.join(run, "preds_dev_logits.npy")).astype(np.float32)
    labels = np.load(os.path.join(run, "preds_dev_labels.npy")).astype(np.uint8)
    rows = ROWS[np.load(os.path.join(run, "preds_dev_note_ids.npy"))]
    idx = np.array([DEV_POS[int(r)] for r in rows])
    assert len(set(idx.tolist())) == N, f"{run}: chunks cover {len(set(idx.tolist()))} of {N} dev documents"
    if pooling == "fc":
        keep = np.zeros(len(idx), bool)
        seen_doc = set()
        for k, i in enumerate(idx):
            if i not in seen_doc:
                keep[k] = True
                seen_doc.add(i)
        logits, labels, idx = logits[keep], labels[keep], idx[keep]
    S = np.full((N, len(classes)), -np.inf, dtype=np.float32)
    np.maximum.at(S, idx, logits)
    Yn = np.zeros((N, len(classes)), dtype=np.uint8)
    Yn[idx] = labels
    assert np.array_equal(Yn, gold(classes)), f"{run}: saved labels differ from the CSV's dev labels"
    return S, Yn


def dev_curve(run):
    states = sorted(glob.glob(os.path.join(run, "checkpoint-*", "trainer_state.json")), key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))
    if not states:
        return None
    hist = json.load(open(states[-1]))["log_history"]
    ev = [h for h in hist if "eval_r_precision" in h]
    tr = {}
    for h in hist:
        if "loss" in h and "epoch" in h:
            tr.setdefault(int(np.ceil(h["epoch"] - 1e-9)), []).append(h["loss"])
    return {"dev_rp_per_epoch": [round(100 * h["eval_r_precision"], 1) for h in ev],
            "train_loss_per_epoch": [round(float(np.mean(v)), 3) for _, v in sorted(tr.items())]}


order = ["never seen", "seen 1-7", "seen 8+", "all", "seen 8-49", "seen 50-199", "seen 200+"]
out = {}
print(f"Dev note-level R-precision x 100 ({N} documents); ties at random in expectation")
for spec in args.runs:
    name, _, run = spec.partition("=")
    classes = classes_of(run)
    out[name] = {"run": run}
    for pooling in ("fc",):
        S, Y = dev_scores(run, classes, pooling)
        out[name][pooling] = {g: rp_random_ties(S, Y, classes, g)[0] for g in order}
    out[name]["curve"] = dev_curve(run)
print("| run | pooling | " + " | ".join(order) + " |")
print("|---|---|" + "---|" * len(order))
for name, r in out.items():
    for pooling in ("fc",):
        print(f"| {name} | {pooling} | " + " | ".join(f"{r[pooling][g]:.1f}" for g in order) + " |")
for name, r in out.items():
    if r["curve"]:
        print(f"{name}: dev per epoch {r['curve']['dev_rp_per_epoch']}; train loss per epoch {r['curve']['train_loss_per_epoch']}")
if args.json:
    json.dump(out, open(args.json, "w"), indent=1)
