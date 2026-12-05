"""Compare PLANT with the baseline on CodiEsp test, over one or more runs (seeds).

    python3 eval_codiesp.py <base dir> [<base dir> ...] [--csv CSV] [--out DIR]

Each <base dir> is one run of scripts/run_codiesp.sh (its BASE, e.g. ../tmp_codiesp_s1). The script
reads, under <base dir>/CODIESP/, labels_partition.json and the test predictions that Stages 2 and 5
save (codiesp_icd10_classify_mistral7b*/ and codiesp_icd10_plantclassify_mistral7b*/:
preds_test_logits.npy, preds_test_labels.npy).

Scores: R-precision (precision in a note's top R codes, R = its number of gold codes) and MAP, x 100,
ranking raw logits. Two levels:
  chunk  every 512-token chunk scored against all of its note's codes (what training reports)
  note   each code's score is its maximum over the note's chunks (one ranking per clinical case)
Code groups come from the CSV and are the same for every run: all (codes in training or test notes),
seen (in at least one training note), never seen (in test notes only), and seen codes by number of
training notes (1, 2-7, 8+).

Uncertainty: for each run, a 95% bootstrap interval over the 250 test notes (2,000 resamples, paired:
both models are scored on the same resampled notes). Across runs, the mean PLANT - baseline
difference with two 95% intervals: "notes" resamples the test notes jointly for all runs (the runs
held fixed), and "seeds" is a t interval over the runs' differences (the runs as replicates; it
needs two or more runs). Also the spread across runs and how many runs PLANT wins.

Writes <out>/eval_codiesp.json and <out>/eval_codiesp.md (default out: results/ next to this script).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

ap = argparse.ArgumentParser()
ap.add_argument("bases", nargs="+")
ap.add_argument("--csv", default=os.path.expanduser("~/.xcube/data/codiesp/codiesp_icd10_full.csv"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
ap.add_argument("--resamples", type=int, default=2000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)


def per_row(scores, y):
    """R-precision and AP per row (NaN where the row has no gold code); ties broken by column order."""
    P = y.sum(1)
    order = np.argsort(-scores, axis=1, kind="stable")
    hits = np.take_along_axis(y, order, 1).astype(np.float64)
    cum = np.cumsum(hits, 1)
    ranks = np.arange(1, y.shape[1] + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rp = np.where(P > 0, cum[np.arange(len(y)), np.maximum(P, 1) - 1] / P, np.nan)
        apr = np.where(P > 0, (hits * cum / ranks).sum(1) / P, np.nan)
    return rp, apr


df = pd.read_csv(args.csv)
sets = lambda s: [frozenset(c for c in x.split(";") if c) for x in df[df.split == s]["labels"].astype(str)]
train_notes, test_notes = sets("train"), sets("test")
train_freq = {}
for codes in train_notes:
    for c in codes:
        train_freq[c] = train_freq.get(c, 0) + 1
seen = set(train_freq)
test_codes = set().union(*test_notes)
GROUPS = {
    "all": seen | (test_codes - seen),
    "seen": seen,
    "never seen": test_codes - seen,
    "seen once": {c for c in seen if train_freq[c] == 1},
    "seen 2-7": {c for c in seen if 2 <= train_freq[c] <= 7},
    "seen 8+": {c for c in seen if train_freq[c] >= 8},
}
N = len(test_notes)


def one_dir(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, f"expected one output dir with saved predictions for {pattern}, found {hits}"
    return hits[0]


def score(d, classes):
    """Per-note sums for every group and level: {(group, level): (rp_sum, ap_sum, count)}, plus means."""
    logits = np.load(os.path.join(d, "preds_test_logits.npy"))
    labels = np.load(os.path.join(d, "preds_test_labels.npy")).astype(np.uint8)
    assert logits.shape == labels.shape and logits.shape[1] == len(classes)
    # chunks of a note are consecutive and share its label row; map each group of chunks to its note
    nid = os.path.join(d, "preds_test_note_ids.npy")
    if os.path.exists(nid):   # saved by the trainer: exact
        _, group = np.unique(np.load(nid), return_inverse=True)
    else:                     # older runs: consecutive chunks with the same label row
        change = np.any(labels[1:] != labels[:-1], axis=1)
        group = np.concatenate([[0], np.cumsum(change)])
    vocab = set(classes)
    note_of = {frozenset(s & vocab): i for i, s in enumerate(test_notes)}
    assert len(note_of) == N, "two test notes share a code set; chunk-to-note mapping is ambiguous"
    gsets = [frozenset(classes[j] for j in np.flatnonzero(labels[np.argmax(group == g)])) for g in range(group[-1] + 1)]
    assert len(gsets) == N and all(s in note_of for s in gsets), f"{d}: chunks do not map onto the {N} test notes"
    note_idx = np.array([note_of[s] for s in gsets])[group]
    note_logits = np.full((N, logits.shape[1]), -np.inf, dtype=np.float32)
    np.maximum.at(note_logits, note_idx, logits)
    note_labels = np.zeros((N, logits.shape[1]), dtype=np.uint8)
    note_labels[note_idx] = labels
    col = {c: j for j, c in enumerate(classes)}
    out, means = {}, {}
    for g, codes in GROUPS.items():
        cols = np.array(sorted(col[c] for c in codes if c in col))
        for level, (s, y, idx) in (("chunk", (logits, labels, note_idx)), ("note", (note_logits, note_labels, np.arange(N)))):
            rp, apr = per_row(s[:, cols], y[:, cols])
            ok = ~np.isnan(rp)
            out[(g, level)] = (np.bincount(idx[ok], rp[ok], minlength=N), np.bincount(idx[ok], apr[ok], minlength=N),
                               np.bincount(idx[ok], minlength=N).astype(float))
            means[(g, level)] = (float(rp[ok].mean()), float(apr[ok].mean()))
    return out, means


runs = {}
for base in args.bases:
    root = os.path.join(base, "CODIESP")
    classes = json.load(open(os.path.join(root, "labels_partition.json")))["classes"]
    b_dir = one_dir(os.path.join(root, "*_classify_*"))
    p_dir = one_dir(os.path.join(root, "*_plantclassify_*"))
    runs[os.path.basename(os.path.normpath(base))] = {"baseline": (b_dir, *score(b_dir, classes)),
                                                     "plant": (p_dir, *score(p_dir, classes))}

W = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(args.resamples)]).astype(float)
result = {"csv": args.csv, "test_notes": N, "groups": {g: len(c) for g, c in GROUPS.items()}, "runs": {}, "summary": {}}
for level in ("note", "chunk"):
    for g in GROUPS:
        diffs, boots = [], []
        for name, r in runs.items():
            b, p = r["baseline"][1][(g, level)], r["plant"][1][(g, level)]
            d = p[0].sum() / p[2].sum() - b[0].sum() / b[2].sum()
            bs = (W @ p[0]) / (W @ p[2]) - (W @ b[0]) / (W @ b[2])
            diffs.append(d)
            boots.append(bs)
            rr = result["runs"].setdefault(name, {"baseline_dir": r["baseline"][0], "plant_dir": r["plant"][0], "scores": {}})
            rr["scores"][f"{level}/{g}"] = {
                "baseline_r_precision": r["baseline"][2][(g, level)][0], "plant_r_precision": r["plant"][2][(g, level)][0],
                "baseline_map": r["baseline"][2][(g, level)][1], "plant_map": r["plant"][2][(g, level)][1],
                "plant_minus_baseline_r_precision": float(d),
                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        mean_boot = np.mean(boots, axis=0)
        n, m = len(diffs), float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1)) if n > 1 else None
        half = float(t_dist.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
        result["summary"][f"{level}/{g}"] = {
            "runs": n, "mean_diff": m, "sd_across_runs": sd,
            "min_diff": float(np.min(diffs)), "max_diff": float(np.max(diffs)), "plant_wins": int(sum(x > 0 for x in diffs)),
            "ci95_mean": [float(np.percentile(mean_boot, 2.5)), float(np.percentile(mean_boot, 97.5))],
            "ci95_seeds": [m - half, m + half] if n > 1 else None,
            "baseline_mean": float(np.mean([r["baseline"][2][(g, level)][0] for r in runs.values()])),
            "plant_mean": float(np.mean([r["plant"][2][(g, level)][0] for r in runs.values()]))}
json.dump(result, open(os.path.join(args.out, "eval_codiesp.json"), "w"), indent=1)

f = lambda x: f"{100 * x:.1f}"
ci = lambda c: "—" if c is None else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
lines = [f"# PLANT vs baseline on CodiEsp test ({len(runs)} run(s), {N} notes)", "",
         "R-precision x 100. Difference = PLANT - baseline. 95% intervals of the mean difference: notes = bootstrap",
         "over test notes, resampled jointly for all runs; seeds = t interval over the runs' differences.", ""]
for level in ("note", "chunk"):
    lines += [f"## {level} level", "",
              "| Codes | Baseline | PLANT | Mean difference | 95%, notes | 95%, seeds | Spread across runs | PLANT wins |",
              "|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        s = result["summary"][f"{level}/{g}"]
        spread = "—" if s["sd_across_runs"] is None else f"sd {f(s['sd_across_runs'])}, {f(s['min_diff'])} to {f(s['max_diff'])}"
        lines.append(f"| {g} ({len(GROUPS[g])}) | {f(s['baseline_mean'])} | {f(s['plant_mean'])} | {100 * s['mean_diff']:+.1f} | "
                     f"{ci(s['ci95_mean'])} | {ci(s['ci95_seeds'])} | {spread} | {s['plant_wins']} of {s['runs']} |")
    lines.append("")
lines += ["## Per run (all codes, note level)", "",
          "| Run | Baseline | PLANT | Difference [95%, notes] | MAP baseline | MAP PLANT |", "|---|---|---|---|---|---|"]
for name, rr in result["runs"].items():
    s = rr["scores"]["note/all"]
    lines.append(f"| {name} | {f(s['baseline_r_precision'])} | {f(s['plant_r_precision'])} | "
                 f"{100 * s['plant_minus_baseline_r_precision']:+.1f} {ci(s['ci95'])} | {f(s['baseline_map'])} | {f(s['plant_map'])} |")
open(os.path.join(args.out, "eval_codiesp.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
