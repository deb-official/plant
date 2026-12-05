"""Write MIG tables for rare and unseen codes for Stage 3's PLANT_MIG_OVERRIDE (training notes and code identities only).

    python3 build_mig_override.py --info <R0 ..._tok_lbl_info.pkl> --csv <csv> \
        --partition <R0 labels_partition.json> --outdir <dir>

Starts from Stage 3's training-only table (`mutual_info_jaccard`, tokens x codes). Neighbours of a
code: the codes WITH training notes sharing its longest ICD prefix (dots ignored, >= 2 characters).
  union_p2          never-seen codes: MIG recomputed on the training notes, a note counting as
                    carrying the code when it carries any neighbour; seen codes unchanged
  smooth1           seen codes: n/(n+1) * own column + 1/(n+1) * neighbours' training-count-weighted
                    mean column (n = training notes); never-seen codes stay empty
  union_p2+smooth1  both
Writes <variant>.pt (float32 tensor, same shape and code order as the input) and a JSON summary.
No dev or test labels are read.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--info", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--partition", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--tokenizer", default="mistralai/Mistral-7B-Instruct-v0.3")
ap.add_argument("--max_length", type=int, default=2048)
ap.add_argument("--min_prefix", type=int, default=2)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

boot = torch.load(args.info, map_location="cpu", weights_only=False)
mig = boot["mutual_info_jaccard"].float().numpy()
part = json.load(open(args.partition))
classes = part["classes"]
assert [str(x) for x in boot["lbs"]] == classes
count = {**part["rare"], **part["not_rare"]}
n_train = np.array([count[c] for c in classes], dtype=np.float64)
seen = n_train > 0
tok = AutoTokenizer.from_pretrained(args.tokenizer)
V, L = mig.shape
assert V == len(tok)

train = pd.read_csv(args.csv)
train = train[train.split == "train"].reset_index(drop=True)          # training notes only
X = np.zeros((len(train), V), dtype=np.float32)
for i, t in enumerate(train["text"].astype(str)):
    X[i, sorted(set(tok(t, truncation=True, max_length=args.max_length)["input_ids"]))] = 1.0
col = {c: j for j, c in enumerate(classes)}
Y = np.zeros((len(train), L), dtype=np.uint8)
for i, labs in enumerate(train["labels"].astype(str)):
    for c in labs.split(";"):
        if c in col:
            Y[i, col[c]] = 1
assert np.array_equal(Y.sum(0) > 0, seen), "training labels disagree with labels_partition.json"


def mig_columns(Xtr, ytr):
    """Jaccard-normalised mutual information between token presence and each label column."""
    N = Xtr.shape[0]
    a = Xtr.T.astype(np.float64) @ ytr.astype(np.float64)
    nT = Xtr.sum(0).astype(np.float64)[:, None]
    nL = ytr.sum(0).astype(np.float64)[None, :]
    p = {(1, 1): a / N, (1, 0): (nT - a) / N, (0, 1): (nL - a) / N}
    p[(0, 0)] = 1 - p[(1, 1)] - p[(1, 0)] - p[(0, 1)]
    pT = {1: nT / N, 0: 1 - nT / N}
    pL = {1: nL / N, 0: 1 - nL / N}
    I = np.zeros_like(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        for (t, l), pj in p.items():
            I += np.nan_to_num(np.where(pj > 0, pj * np.log(pj / (pT[t] * pL[l])), 0.0))
        H = lambda q: -np.nan_to_num(np.where(q > 0, q * np.log(q), 0.0)) - np.nan_to_num(np.where(q < 1, (1 - q) * np.log(1 - q), 0.0))
        HT, HL = H(pT[1]), H(pL[1])
    return (I / (HT + HL - I + 1e-15)).astype(np.float32)


key = lambda c: c.replace(".", "")
seen_idx = np.flatnonzero(seen)
seen_keys = [key(classes[j]) for j in seen_idx]


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def neighbours(j):
    kj, best, nb = key(classes[j]), 0, []
    for s, ks in zip(seen_idx, seen_keys):
        if s == j:
            continue
        m = lcp(kj, ks)
        if m > best:
            best, nb = m, [s]
        elif m == best and m > 0:
            nb.append(s)
    return nb if best >= args.min_prefix else []


nb = {j: neighbours(j) for j in range(L)}
nbcol = np.zeros_like(mig)
for j, ns in nb.items():
    if ns:
        w = n_train[ns]
        nbcol[:, j] = (mig[:, ns] * (w / w.sum())).sum(1)

unseen_with_nb = [j for j in np.flatnonzero(~seen) if nb[j]]
union = mig.copy()
union[:, unseen_with_nb] = mig_columns(X, np.stack([Y[:, nb[j]].max(1) for j in unseen_with_nb], 1))

smooth = mig.copy()
seen_with_nb = [j for j in seen_idx if nb[j]]
lam = (n_train / (n_train + 1.0))[seen_with_nb]
smooth[:, seen_with_nb] = lam * mig[:, seen_with_nb] + (1 - lam) * nbcol[:, seen_with_nb]

both = smooth.copy()
both[:, unseen_with_nb] = union[:, unseen_with_nb]

summary = {"shape": [V, L], "never_seen_codes": int((~seen).sum()), "never_seen_with_neighbours": len(unseen_with_nb),
           "seen_codes": int(seen.sum()), "seen_with_neighbours": len(seen_with_nb), "min_prefix": args.min_prefix}
for name, table in (("union_p2", union), ("smooth1", smooth), ("union_p2+smooth1", both)):
    assert table.shape == mig.shape and np.isfinite(table).all()
    torch.save(torch.from_numpy(table), os.path.join(args.outdir, f"{name}.pt"))
    summary[name] = {"all_zero_columns": int((table.max(0) <= 1e-12).sum())}
json.dump(summary, open(os.path.join(args.outdir, "summary.json"), "w"), indent=1)
print(json.dumps(summary))
