"""Why arm 1 stalled (dev only, CPU): what scale and what ranking its own logits learned under the head.

    cd scripts && python3 plantd_stall_check.py --csv CSV --tokenizer TOK --a1 A1_DIR --a0 A0_DIR [--gamma 1]

In arm 1's saved dev outputs s (the head's, gamma 1, kappa 1), a never-seen code has lam = 0, so
s_c = mu + gamma * sd * E_c exactly: mu is their common value at E = 0 and (s_c - mu) / (gamma * E_c) is the sd
the head used. A seen code's own logit is recovered as mu + (s_c - mu - gamma * sd * E_c) / lam_c. Compared
with arm 0 (the same Stage 5 without the head): the chunk sd of its logits, and note-level R-precision of the
recovered logits alone, by group.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from build_desc_keys import build_keys, evidence, note_presence

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--a1", required=True)
ap.add_argument("--a0", required=True)
ap.add_argument("--gamma", type=float, default=1.0)
args = ap.parse_args()

classes = json.load(open(os.path.join(os.path.dirname(os.path.normpath(args.a1)), "labels_partition.json")))["classes"]
tok = AutoTokenizer.from_pretrained(args.tokenizer)
keys = build_keys(args.csv, classes, tok)
n = np.asarray(keys["n_train"])
lam = n / (n + 1.0)
df = pd.read_csv(args.csv)
dv = df[df.split == "dev"].reset_index(drop=True)
E_note = evidence(note_presence(dv["text"].astype(str).tolist(), tok, keys["key_tok"]), keys).astype(np.float64)
sets_dv = [frozenset(c for c in x.split(";") if c) for x in dv["labels"].astype(str)]
note_of = {s & set(classes): i for i, s in enumerate(sets_dv)}


def load(d):
    lg = np.load(os.path.join(d, "preds_dev_logits.npy")).astype(np.float64)
    lb = np.load(os.path.join(d, "preds_dev_labels.npy")).astype(np.uint8)
    rows = np.array([note_of[frozenset(classes[j] for j in np.flatnonzero(r))] for r in lb])
    return lg, lb, rows


s, lb, rows = load(args.a1)
E = E_note[rows]
never = n == 0
mu = np.array([np.median(s[i, never & (E[i] == 0)]) for i in range(len(s))])
ratio = [(s[i, never & (E[i] > 0)] - mu[i]) / (args.gamma * E[i, never & (E[i] > 0)]) for i in range(len(s))]
sd_used = np.array([np.median(r) for r in ratio])
spread_within = np.array([np.std(r) for r in ratio])
own = np.where(lam > 0, mu[:, None] + (s - mu[:, None] - args.gamma * sd_used[:, None] * E) / np.where(lam > 0, lam, 1.0), -np.inf)
a0, lb0, rows0 = load(args.a0)
print(f"arm 1: sd used by the head, per chunk: median {np.median(sd_used):.3f} (IQR {np.percentile(sd_used, 25):.3f}-{np.percentile(sd_used, 75):.3f}); "
      f"spread of the estimate within a chunk {np.median(spread_within):.2e}; mu median {np.median(mu):.2f}")
print(f"arm 0: chunk sd of its logits: median {np.median(a0.std(1)):.3f}; mean {np.median(a0.mean(1)):.2f}")
own_sd = np.array([np.std(own[i, lam > 0]) for i in range(len(own))])
print(f"arm 1: recovered own logits of seen codes, chunk sd median {np.median(own_sd):.3f} (should equal the sd used: {np.median(sd_used):.3f})")

freq = Counter(c for x in df[df.split == "train"]["labels"].astype(str) for c in x.split(";") if c)
col = {c: j for j, c in enumerate(classes)}
G = {"seen 8+": [col[c] for c in classes if freq.get(c, 0) >= 8], "seen 1-7": [col[c] for c in classes if 1 <= freq.get(c, 0) <= 7],
     "seen 2-7": [col[c] for c in classes if 2 <= freq.get(c, 0) <= 7], "all seen": [col[c] for c in classes if freq.get(c, 0) >= 1]}


def rp(chunk_scores, lbl, rws, cols):
    S = np.full((len(sets_dv), len(classes)), -np.inf)
    np.maximum.at(S, rws, chunk_scores)
    Y = np.zeros((len(sets_dv), len(classes)), np.uint8)
    Y[rws] = lbl
    s_, y = S[:, cols], Y[:, cols]
    R = y.sum(1)
    ok = R > 0
    cum = np.cumsum(np.take_along_axis(y, np.argsort(-s_, axis=1, kind="stable"), 1), 1)
    return 100 * float(np.mean(cum[ok, R[ok] - 1] / R[ok]))


print("note-level R-precision x 100, codes ranked within the group:")
for g, cols in G.items():
    cols = np.array(cols)
    print(f"  {g:9s}  arm 1 own logits (recovered) {rp(own, lb, rows, cols):5.1f}   arm 1 head output {rp(s, lb, rows, cols):5.1f}   arm 0 {rp(a0, lb0, rows0, cols):5.1f}")
