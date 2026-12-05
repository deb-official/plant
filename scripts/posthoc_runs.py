"""PLANT-D, inference-time form: the description head applied to stored Stage 2 / Stage 5 chunk logits (CPU).

    python3 posthoc_runs.py --csv CSV --tokenizer TOK --codes_dir DIR --out OUT \
        [--gamma_plant 1] [--gamma_base 0.5] [--kappa 1] --run NAME BASE [--run ...]

BASE is a stored run (<BASE>/CODIESP/ with labels_partition.json, *_classify_* and *_plantclassify_* holding
preds_{dev,test}_{logits,labels,note_ids}.npy). For every chunk, the head of multilabel_classify.py
(DescriptionEvidence, exact kernel, evaluation mode) with the rule fixed in the PLANT-D design:

    logit'_c = mu + lam_c * (logit_c - mu) + gamma * sd * E_c,   lam_c = n_c / (n_c + kappa)

mu, sd = the chunk's mean and standard deviation over all codes; E = the description evidence of the chunk's
note (build_desc_keys.py: keys from training notes and the code lists only). gamma 1 for PLANT, 0.5 for the
baseline (chosen on dev before training, design 2.2). Writes, per run:
  OUT/<NAME>/CODIESP/          PLANT-D vs baseline-D  (eval_codiesp.py, eval_codiesp_rq6.py)
  OUT/<NAME>_vs_plant/CODIESP/ PLANT-D in the Stage 5 slot, stored PLANT in the Stage 2 slot, so that
                               eval_codiesp.py's "PLANT - baseline" reads as PLANT-D - PLANT
Chunks are mapped to notes by their code sets (unique per note, checked); labels and note ids are copied.
"""
import argparse
import glob
import json
import os
import shutil
from collections import Counter

import sys

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # build_desc_keys.py sits next to this script
from build_desc_keys import DEFAULT_CODES_DIR, build_keys, evidence, note_presence   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--codes_dir", default=DEFAULT_CODES_DIR)
ap.add_argument("--out", required=True)
ap.add_argument("--gamma_plant", type=float, default=1.0)
ap.add_argument("--gamma_base", type=float, default=0.5)
ap.add_argument("--kappa", type=float, default=1.0)
ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "BASE"))
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
df = pd.read_csv(args.csv)
part0 = json.load(open(os.path.join(args.run[0][1], "CODIESP", "labels_partition.json")))
classes = part0["classes"]
keys = build_keys(args.csv, classes, tok, args.codes_dir)
n = np.asarray(keys["n_train"])
lam = (n / (n + args.kappa)).astype(np.float32)
E = {}
note_of = {}
for split in ("dev", "test"):
    d = df[df.split == split].reset_index(drop=True)
    E[split] = evidence(note_presence(d["text"].astype(str).tolist(), tok, keys["key_tok"]), keys)
    sets = [frozenset(c for c in str(x).split(";") if c) & set(classes) for x in d["labels"]]
    note_of[split] = {s: i for i, s in enumerate(sets)}
    assert len(note_of[split]) == len(sets), f"two {split} notes share a code set"
print(json.dumps({k: keys["summary"][k] for k in ("keys", "s_D", "codes_with_own_description", "codes_without_keys")}))


def one(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def head(d, split, gamma):
    lg = np.load(os.path.join(d, f"preds_{split}_logits.npy")).astype(np.float64)
    lb = np.load(os.path.join(d, f"preds_{split}_labels.npy")).astype(np.uint8)
    assert lg.shape == lb.shape and lg.shape[1] == len(classes)
    rows = np.array([note_of[split][frozenset(classes[j] for j in np.flatnonzero(r))] for r in lb])
    mu, sd = lg.mean(1, keepdims=True), lg.std(1, keepdims=True)
    return (mu + lam * (lg - mu) + gamma * sd * E[split][rows]).astype(np.float32)


def write(src_dir, dst_dir, logits_by_split):
    os.makedirs(dst_dir, exist_ok=True)
    for split in ("dev", "test"):
        np.save(os.path.join(dst_dir, f"preds_{split}_logits.npy"), logits_by_split[split])
        for f in (f"preds_{split}_labels.npy", f"preds_{split}_note_ids.npy"):
            shutil.copy2(os.path.join(src_dir, f), dst_dir)


for name, base in args.run:
    root = os.path.join(base, "CODIESP")
    part = json.load(open(os.path.join(root, "labels_partition.json")))
    assert part["classes"] == classes, f"{base}: a different code order"
    b_dir, p_dir = one(os.path.join(root, "*_classify_*")), one(os.path.join(root, "*_plantclassify_*"))
    pd_ = {s: head(p_dir, s, args.gamma_plant) for s in ("dev", "test")}
    bd_ = {s: head(b_dir, s, args.gamma_base) for s in ("dev", "test")}
    stored_p = {s: np.load(os.path.join(p_dir, f"preds_{s}_logits.npy")).astype(np.float32) for s in ("dev", "test")}
    for out_name, pairs in ((name, ((b_dir, bd_, "classify"), (p_dir, pd_, "plantclassify"))),
                            (f"{name}_vs_plant", ((p_dir, stored_p, "classify"), (p_dir, pd_, "plantclassify")))):
        o = os.path.join(args.out, out_name, "CODIESP")
        os.makedirs(o, exist_ok=True)
        shutil.copy2(os.path.join(root, "labels_partition.json"), o)
        for src, lg, slot in pairs:
            tag = os.path.basename(os.path.normpath(src)).split("_")[-2:]       # e.g. mistral7b s1
            write(src, os.path.join(o, f"codiesp_icd10_{slot}_{'_'.join(tag)}_pd"), lg)
    print(f"{name}: wrote {args.out}/{name} and {args.out}/{name}_vs_plant", flush=True)
