#!/usr/bin/env python3
"""CodiEsp test, note-level R-precision x 100 by training-frequency band, for the STORED systems only
(no new model is scored on test): baseline (Stage 2) and PLANT (Stage 5) of CODIESP-SEEDS-2026-11-22
(Mistral, 7 seeds) and RQ6-CODIESP-2026-11-25 (Llama, 5 seeds); their inference-time D forms from
PLANT-D-2026-11-26 (results/runs, Llama results/runs_llama_v3); the dev-chosen training-free regime
(Mistral TF-2, Llama TF-0).

Scoring is copied from eval_codiesp_rq6.py (PLANT-D-2026-11-26/tools, plant-private 232c03e): a code's
score in a case is its maximum over the case's chunks; ties broken by column order; a band ranks only
its own codes and is averaged over the cases that carry at least one of them. Added: the 8+ band split
8-49 / 50-199 / 200+, as in the EURLEX D1 scorer. Means and per-seed values only; no tests.

    python3 codiesp_bands.py STORE_ARTIFACTS OUT.json
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

S_ROOT, OUT = sys.argv[1], sys.argv[2]
CSV = os.path.join(S_ROOT, "CODIESP-SEEDS-2026-11-22/data/codiesp_icd10_full.csv")

df = pd.read_csv(CSV)
cases = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test")}
sets = {s: [frozenset(c for c in x.split(";") if c) for x in d["labels"].astype(str)] for s, d in cases.items()}
train_freq = Counter(c for codes in sets["train"] for c in codes)
seen = set(train_freq)
test_codes = set().union(*sets["test"])
GROUPS = {"never seen": test_codes - seen, "seen 1-7": {c for c in seen if train_freq[c] <= 7},
          "seen 8+": {c for c in seen if train_freq[c] >= 8},
          "seen 8-49": {c for c in seen if 8 <= train_freq[c] <= 49},
          "seen 50-199": {c for c in seen if 50 <= train_freq[c] <= 199},
          "seen 200+": {c for c in seen if train_freq[c] >= 200},
          "all": seen | (test_codes - seen),
          "seen once": {c for c in seen if train_freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= train_freq[c] <= 7}}
ORDER = ["never seen", "seen 1-7", "seen 8+", "seen 8-49", "seen 50-199", "seen 200+", "all", "seen once", "seen 2-7"]
N = len(sets["test"])


def gold(classes):
    col = {c: j for j, c in enumerate(classes)}
    Y = np.zeros((N, len(classes)), dtype=np.uint8)
    for i, codes in enumerate(sets["test"]):
        Y[i, [col[c] for c in codes]] = 1
    return Y


def rp_cases(S, Y, classes, group):
    """eval_codiesp_rq6.per_case's R-precision (ties by column order); NaN for a case without a code of the group."""
    col = {c: j for j, c in enumerate(classes)}
    cols = np.array(sorted(col[c] for c in GROUPS[group] if c in col), dtype=np.int64)
    if len(cols) == 0:                                               # an empty band (CodiEsp has no code in 200+ notes)
        return np.full(len(Y), np.nan)
    s, y = S[:, cols], Y[:, cols]
    R = y.sum(1)
    order = np.argsort(-s, axis=1, kind="stable")
    hits = np.take_along_axis(y, order, 1).astype(np.float64)
    cum = np.cumsum(hits, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(R > 0, cum[np.arange(len(y)), np.maximum(R, 1) - 1] / R, np.nan)


def note_scores(d, classes):
    """eval_codiesp_rq6.note_scores: test logits pooled to cases (max over chunks), rows in CSV test order."""
    logits = np.load(os.path.join(d, "preds_test_logits.npy"))
    labels = np.load(os.path.join(d, "preds_test_labels.npy")).astype(np.uint8)
    assert logits.shape == labels.shape and logits.shape[1] == len(classes)
    nid = os.path.join(d, "preds_test_note_ids.npy")
    if os.path.exists(nid):
        _, group = np.unique(np.load(nid), return_inverse=True)
    else:
        change = np.any(labels[1:] != labels[:-1], axis=1)
        group = np.concatenate([[0], np.cumsum(change)])
    vocab = set(classes)
    note_of = {frozenset(s & vocab): i for i, s in enumerate(sets["test"])}
    assert len(note_of) == N
    gsets = [frozenset(classes[j] for j in np.flatnonzero(labels[np.argmax(group == g)])) for g in range(group[-1] + 1)]
    assert len(gsets) == N and all(s in note_of for s in gsets), f"{d}: chunks do not map onto the {N} test cases"
    idx = np.array([note_of[s] for s in gsets])[group]
    S = np.full((N, len(classes)), -np.inf, dtype=np.float32)
    np.maximum.at(S, idx, logits)
    Yn = np.zeros((N, len(classes)), dtype=np.uint8)
    Yn[idx] = labels
    return S, Yn


def tf_test(path, classes):
    z = np.load(path)
    col = {c: j for j, c in enumerate(z["codes"])}
    assert set(col) == set(classes)
    assert list(z["test_ids"]) == list(cases["test"]["note_id"])
    return z["S_test"][:, np.array([col[c] for c in classes])]


def one(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


LLMS = {
    "mistral7b": {"seeds": range(1, 8), "base": "CODIESP-SEEDS-2026-11-22/*/box/plant/tmp_codiesp_s{s}/CODIESP",
                  "d": "PLANT-D-2026-11-26/results/runs/mistral7b_s{s}/CODIESP",
                  "tf": ("TF-2", "RQ6-CODIESP-2026-11-25/box-e-trainfree/box/tf_codiesp/scores_Mistral-7B-Instruct-v0-3_few.npz")},
    "llama8b": {"seeds": range(1, 6), "base": "RQ6-CODIESP-2026-11-25/*/box/plant/tmp_codiesp_llama_s{s}/CODIESP",
                "d": "PLANT-D-2026-11-26/results/runs_llama_v3/llama8b_s{s}/CODIESP",
                "tf": ("TF-0", "RQ6-CODIESP-2026-11-25/box-e-trainfree/box/tf_codiesp/scores_Llama-3-1-8B-Instruct_zero.npz")},
}

classes, out = None, {"csv": CSV, "test_cases": N, "systems": {}}
for llm, cfg in LLMS.items():
    runs = {"baseline": [], "baseline + D": [], "PLANT": [], "PLANT-D": []}
    dirs = []
    for s in cfg["seeds"]:
        roots = glob.glob(os.path.join(S_ROOT, cfg["base"].format(s=s)))
        assert len(roots) == 1, roots
        root, droot = roots[0], os.path.join(S_ROOT, cfg["d"].format(s=s))
        for r in (root, droot):
            c = json.load(open(os.path.join(r, "labels_partition.json")))["classes"]
            classes = classes or c
            assert c == classes, f"{r}: a different label space"
        pick = {"baseline": one(os.path.join(root, "*_classify_*")), "PLANT": one(os.path.join(root, "*_plantclassify_*")),
                "baseline + D": one(os.path.join(droot, "*_classify_*")), "PLANT-D": one(os.path.join(droot, "*_plantclassify_*"))}
        dirs.append(pick)
        for name, d in pick.items():
            S, Yn = note_scores(d, classes)
            assert np.array_equal(Yn, gold(classes)), f"{d}: saved labels differ from the CSV's test labels"
            runs[name].append({g: rp_cases(S, Yn, classes, g) for g in ORDER})
    Y = gold(classes)
    reg, path = cfg["tf"]
    S = tf_test(os.path.join(S_ROOT, path), classes)
    runs[f"training-free ({reg})"] = [{g: rp_cases(S, Y, classes, g) for g in ORDER}]
    res = {}
    for name, per_seed in runs.items():
        res[name] = {g: ({"mean": float(100 * np.mean([np.nanmean(r[g]) for r in per_seed])),
                          "per_seed": [round(float(100 * np.nanmean(r[g])), 2) for r in per_seed]}
                         if np.isfinite(per_seed[0][g]).any() else {"mean": None, "per_seed": []}) for g in ORDER}
    out["systems"][llm] = {"seeds": len(list(cfg["seeds"])), "runs": dirs, "tf": path, "scores": res}

Y = gold(classes)
col = {c: j for j, c in enumerate(classes)}
out["bands"] = {}
for g in ORDER:
    cols = [col[c] for c in GROUPS[g] if c in col]
    yy = Y[:, cols]
    out["bands"][g] = {"codes_in_test_gold": int((yy.sum(0) > 0).sum()), "test_cases": int((yy.sum(1) > 0).sum()),
                       "gold_pairs": int(yy.sum()), "codes_in_band": len(cols)}
json.dump(out, open(OUT, "w"), indent=1)

print("| LLM | system | " + " | ".join(ORDER) + " |")
print("|---|---|" + "---|" * len(ORDER))
for llm, v in out["systems"].items():
    for name, r in v["scores"].items():
        print(f"| {llm} | {name} | " + " | ".join("-" if r[g]["mean"] is None else f"{r[g]['mean']:.1f}" for g in ORDER) + " |")
for g, b in out["bands"].items():
    print(f"BANDS|{g}|codes in band {b['codes_in_band']}|in test gold {b['codes_in_test_gold']}|test cases {b['test_cases']}|gold pairs {b['gold_pairs']}")
