"""Pooling sensitivity check: write centred copies of stored runs for eval_codiesp.py (CPU).

    python centre_runs.py --out DIR --run NAME RUN_CODIESP_DIR [--run ...]

For each stored run (<base>/CODIESP with labels_partition.json and the Stage 2 and Stage 5 output dirs),
writes DIR/NAME/CODIESP/ with labels_partition.json and the same two output dirs, holding the saved test
predictions with every chunk's logits shifted by minus their mean over all codes. Labels and note ids are
copied unchanged. eval_codiesp.py then pools each code's maximum over a note's chunks as usual, so the
note score becomes max over chunks of (logit - chunk mean). Chunk-level rankings are unchanged by the
shift (a constant per row), which the comparison checks.
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "CODIESP_DIR"))
args = ap.parse_args()


def one(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


for name, src in args.run:
    dst = os.path.join(args.out, name, "CODIESP")
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(os.path.join(src, "labels_partition.json"), dst)
    L = len(json.load(open(os.path.join(src, "labels_partition.json")))["classes"])
    for pat in ("*_classify_*", "*_plantclassify_*"):
        d = one(os.path.join(src, pat))
        o = os.path.join(dst, os.path.basename(d))
        os.makedirs(o, exist_ok=True)
        lg = np.load(os.path.join(d, "preds_test_logits.npy"))
        assert lg.ndim == 2 and lg.shape[1] == L, (d, lg.shape)
        mu = lg.astype(np.float64).mean(1, keepdims=True)
        np.save(os.path.join(o, "preds_test_logits.npy"), (lg.astype(np.float64) - mu).astype(np.float32))
        for f in ("preds_test_labels.npy", "preds_test_note_ids.npy"):
            shutil.copy2(os.path.join(d, f), o)
        print(f"{name}: {os.path.basename(d)} {lg.shape}, chunk means: mean {mu.mean():.2f}, sd {mu.std():.2f}", flush=True)
