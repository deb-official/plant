"""PLANT-D pilot: the dev-only decision fixed in the design (section 3.3). Reads preds_dev_*.npy only.

    cd scripts && python3 plantd_pilot_gate.py --csv CSV --partition labels_partition.json --tokenizer TOK \
        --out gate.json --run SEED ARM DIR [--run ...]

ARM is a0 (Stage 5 unchanged), a1 (exact head, lam fixed), a2/a3 (contextual head, dropout / fixed),
aB (baseline-D), aU (queries of rare codes reset), stored_plant / stored_base (the stored seven-seed run).
Dev, note-level R-precision x 100 by code group (as the design's dev probe and eval_codiesp_rq6.py).

Rules (mean over the seeds unless "each seed"):
- reference arm a1; a2 or a3 replaces it only if ahead by >= 0.5 on all codes and not more than 1.0 behind
  it on codes seen 8+ times; between a2 and a3, the higher.
- go to the full runs only if the chosen arm is >= 5.0 above a0 on all codes on EACH seed, not more than
  1.0 below a0 on codes seen 8+ times, >= 20 on never-seen codes and >= 12 on codes seen 1-7 times.
- post-hoc check: the rule applied on CPU to a0's saved dev logits; if a1 is more than 1.0 below it,
  training through the head hurts (stop and report the post-hoc form).
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from transformers import AutoTokenizer

from build_desc_keys import DEFAULT_CODES_DIR, _check_dev, build_keys

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--partition", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--codes_dir", default=DEFAULT_CODES_DIR)
ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("SEED", "ARM", "DIR"))
ap.add_argument("--out", required=True)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
keys = build_keys(args.csv, json.load(open(args.partition))["classes"], tok, args.codes_dir)
res = _check_dev(args.csv, keys, tok, [d for _, _, d in args.run])
score = defaultdict(dict)          # arm -> seed -> {group: R-p}
for seed, arm, d in args.run:
    score[arm][int(seed)] = res[d]["alone"]
    if arm == "a0":
        score["a0 + rule (post hoc)"][int(seed)] = res[d]["rule gamma=1"]
    if arm == "stored_plant":
        score["stored_plant + rule (post hoc)"][int(seed)] = res[d]["rule gamma=1"]
    if arm == "stored_base":
        score["stored_base + rule 0.5 (post hoc)"][int(seed)] = res[d]["rule gamma=0.5"]
mean = lambda arm, g: float(np.mean([v[g] for v in score[arm].values()]))
G = ["never seen", "seen 1-7", "seen 8+", "all", "seen once", "seen 2-7"]
print("\ndev, note-level R-precision x 100, mean of seeds (per seed for all codes)")
print(f"{'':34s}" + "".join(f"{g:>12s}" for g in G))
for arm in score:
    print(f"{arm:34s}" + "".join(f"{mean(arm, g):12.1f}" for g in G)
          + "   all per seed: " + " ".join(f"s{s} {v['all']:.1f}" for s, v in sorted(score[arm].items())))

dec = {}
chosen = "a1"
for cand in ("a2", "a3"):
    if cand in score and "a1" in score:
        ok = mean(cand, "all") >= mean("a1", "all") + 0.5 and mean(cand, "seen 8+") >= mean("a1", "seen 8+") - 1.0
        dec[f"{cand} qualifies to replace a1"] = bool(ok)
        if ok and (chosen == "a1" or mean(cand, "all") > mean(chosen, "all")):
            chosen = cand
dec["chosen arm"] = chosen
if chosen in score and "a0" in score:
    seeds = sorted(set(score[chosen]) & set(score["a0"]))
    per_seed = {s: score[chosen][s]["all"] - score["a0"][s]["all"] for s in seeds}
    dec["chosen - a0, all codes, per seed"] = per_seed
    checks = {
        "each seed >= a0 + 5.0 on all codes": all(v >= 5.0 for v in per_seed.values()),
        "mean seen 8+ >= a0 - 1.0": mean(chosen, "seen 8+") >= mean("a0", "seen 8+") - 1.0,
        "mean never seen >= 20": mean(chosen, "never seen") >= 20.0,
        "mean seen 1-7 >= 12": mean(chosen, "seen 1-7") >= 12.0,
    }
    dec["checks"] = checks
    dec["GO to full runs"] = all(checks.values())
    if "a1" in score and "a0 + rule (post hoc)" in score:
        gap = mean("a1", "all") - mean("a0 + rule (post hoc)", "all")
        dec["a1 - post-hoc rule on a0, all codes"] = gap
        dec["training through the head hurts (a1 more than 1.0 below post hoc)"] = bool(gap < -1.0)
print("\n" + json.dumps(dec, indent=1))
json.dump({"scores": score, "decision": dec, "runs": args.run}, open(args.out, "w"), indent=1)
