#!/usr/bin/env python3
"""Keep only each document's first chunk in stored Stage 2 / Stage 5 predictions (README_EURLEX57K_RQ6.md, amendment).

chunk_text (multilabel_classify.py) takes windows of max_length - 2 = 510 tokens and steps 510 - overlap = 500 tokens.
A EURLEX57K document of 501-510 tokens therefore gets a second chunk holding only its last 1-10 tokens, which the first
chunk already holds. This writes copies of the run dirs without those tail chunks; posthoc_eurlex.py and
eval_eurlex_rq6.py then run on the copies unchanged.

    python3 first_chunk.py --csv CSV --out OUT BASE [BASE ...]     # writes OUT/<name of BASE>/EURLEX57K/<run dir>/...

Checks, per run dir and split: every document's chunks are consecutive; a document has two chunks exactly when it
has more than 500 tokens; and no document has more than 510 tokens, so the first chunk holds the whole document.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trainer_rows import trainer_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--root", default="EURLEX57K")
ap.add_argument("bases", nargs="+")
args = ap.parse_args()

df = pd.read_csv(args.csv)
assert df["num_tokens"].max() <= 510, "a document longer than one window: its first chunk would not hold all of it"
ROWS = trainer_rows(args.csv)
summary = {}
for base in args.bases:
    root = os.path.join(base, args.root)
    o_root = os.path.join(args.out, os.path.basename(os.path.normpath(base)), args.root)
    os.makedirs(o_root, exist_ok=True)
    shutil.copy2(os.path.join(root, "labels_partition.json"), o_root)
    dirs = [d for d in sorted(glob.glob(os.path.join(root, "*classify_*")))
            if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert dirs, f"{root}: no run dir with saved predictions"
    for d in dirs:
        od = os.path.join(o_root, os.path.basename(d))
        os.makedirs(od, exist_ok=True)
        for split in ("dev", "test"):
            rows = ROWS[np.load(os.path.join(d, f"preds_{split}_note_ids.npy"))]
            first = np.r_[True, rows[1:] != rows[:-1]]
            n_chunks = Counter(rows.tolist())
            assert first.sum() == len(n_chunks), f"{d} {split}: a document's chunks are not consecutive"
            ntok = df.loc[list(n_chunks), "num_tokens"].to_numpy()
            assert np.array_equal(np.array(list(n_chunks.values())), 1 + (ntok > 500)), \
                f"{d} {split}: chunk counts differ from 1 + (num_tokens > 500)"
            for f in ("logits", "labels", "note_ids"):
                a = np.load(os.path.join(d, f"preds_{split}_{f}.npy"))
                assert len(a) == len(rows)
                np.save(os.path.join(od, f"preds_{split}_{f}.npy"), a[first])
            summary[f"{os.path.basename(os.path.normpath(base))}/{os.path.basename(d)}/{split}"] = {
                "chunks": int(len(rows)), "documents": int(first.sum()), "tail_chunks_dropped": int((~first).sum())}
json.dump(summary, open(os.path.join(args.out, "first_chunk.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
