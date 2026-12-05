"""RQ6 of the paper on CodiEsp: PLANT against the same LLM fine-tuned without PLANT and against a
training-free LLM pipeline, by how often a code occurs in training, with significance tests.

    python3 eval_codiesp_rq6.py \
        --runs mistral7b ../tmp_codiesp_s1 ... ../tmp_codiesp_s7 \
        --runs llama8b ../tmp_codiesp_llama_s1 ... ../tmp_codiesp_llama_s5 \
        --tf mistral7b CACHE/scores_Mistral-7B-Instruct-v0-3_zero.npz CACHE/scores_Mistral-7B-Instruct-v0-3_few.npz \
        --tf llama8b CACHE/scores_Llama-3-1-8B-Instruct_zero.npz CACHE/scores_Llama-3-1-8B-Instruct_few.npz \
        [--csv CSV] [--out DIR]

Systems, on the same 250 test cases and code columns:
  baseline   Stage 2 of each run (fine-tuned without PLANT), one per seed
  PLANT      Stage 5 of each run, one per seed
  TF-0/TF-2  train_free_codiesp.py: the same LLM off the shelf, zero or two in-context examples (one
             deterministic run each). The regime of the primary comparison is chosen on dev, per LLM,
             by note-level R-precision on all codes.
  prior      every case ranked by training frequency (a reference, no model)

Metric: note-level R-precision x 100. For the trained models a code's score in a case is its maximum
over the case's 512-token chunks, as in eval_codiesp.py; the training-free pipeline reads the whole case.
Groups by number of training notes: never seen (0), 1-7, 8+, all (primary); once, 2-7 (secondary). A
group ranks only its own codes and is averaged over the cases that carry at least one of them. Also MAP
and the paper's P@k (P@1 never seen, P@5 1-7, P@8 8+, P@15 all; averaged over all cases, a case without
a code of the group scoring 0).

Tests (README, section 5, fixed before the runs). Primary: PLANT minus the dev-chosen training-free
regime, 2 LLMs x 4 groups. PLANT is its mean over seeds. Per cell: the difference; a 95% bootstrap
interval over test cases (resamples of the 250 cases, seeds held fixed); a two-sided paired sign-flip
permutation test over test cases; Holm adjustment over the 8 cells; in how many seeds PLANT is ahead,
and a t interval over seeds. Secondary family: PLANT minus baseline in the same cells, seeds paired.

Writes <out>/eval_codiesp_rq6.json and <out>/eval_codiesp_rq6.md (default out: results/codiesp_rq6/).
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", nargs="+", action="append", required=True, help="LLM BASE [BASE ...]")
ap.add_argument("--tf", nargs="+", action="append", default=[], help="LLM NPZ [NPZ ...] (scores_<model>_<mode>.npz)")
ap.add_argument("--csv", default=os.path.expanduser("~/.xcube/data/codiesp/codiesp_icd10_full.csv"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "codiesp_rq6"))
ap.add_argument("--resamples", type=int, default=2000)
ap.add_argument("--permutations", type=int, default=20000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)

PRIMARY = ["never seen", "seen 1-7", "seen 8+", "all"]
SECONDARY = ["seen once", "seen 2-7"]
PAPER_K = {"never seen": 1, "seen 1-7": 5, "seen 8+": 8, "all": 15}
REGIME = {"zero": "TF-0", "few": "TF-2"}

# ---------------------------------------------------------------- data and groups
df = pd.read_csv(args.csv)
cases = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test")}
sets = {s: [frozenset(c for c in x.split(";") if c) for x in d["labels"].astype(str)] for s, d in cases.items()}
train_freq = Counter(c for codes in sets["train"] for c in codes)
seen = set(train_freq)


def groups(split):
    codes = set().union(*sets[split])
    return {"never seen": codes - seen, "seen 1-7": {c for c in seen if train_freq[c] <= 7},
            "seen 8+": {c for c in seen if train_freq[c] >= 8}, "all": seen | (codes - seen),
            "seen once": {c for c in seen if train_freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= train_freq[c] <= 7}}


GROUPS = {s: groups(s) for s in ("dev", "test")}
N = len(sets["test"])


def gold(split, classes):
    col = {c: j for j, c in enumerate(classes)}
    Y = np.zeros((len(sets[split]), len(classes)), dtype=np.uint8)
    for i, codes in enumerate(sets[split]):
        Y[i, [col[c] for c in codes]] = 1
    return Y


def per_case(S, Y, classes, split, group, k=None):
    """Per case: R-precision and AP (NaN for a case without a code of the group), P@k (0 for such a case)."""
    col = {c: j for j, c in enumerate(classes)}
    cols = np.array(sorted(col[c] for c in GROUPS[split][group] if c in col))
    s, y = S[:, cols], Y[:, cols]
    R = y.sum(1)
    order = np.argsort(-s, axis=1, kind="stable")                  # ties broken by column order
    hits = np.take_along_axis(y, order, 1).astype(np.float64)
    cum = np.cumsum(hits, 1)
    ranks = np.arange(1, len(cols) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rp = np.where(R > 0, cum[np.arange(len(y)), np.maximum(R, 1) - 1] / R, np.nan)
        apr = np.where(R > 0, (hits * cum / ranks).sum(1) / R, np.nan)
    pk = cum[:, min(k, len(cols)) - 1] / k if k else None
    return rp, apr, pk


# ---------------------------------------------------------------- trained models (as in eval_codiesp.py)
def one_dir(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, f"expected one output dir with saved predictions for {pattern}, found {hits}"
    return hits[0]


def note_scores(d, classes):
    """Test logits pooled to cases (each code's maximum over a case's chunks), rows in CSV test order."""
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
    assert len(note_of) == N, "two test cases share a code set; chunk-to-case mapping is ambiguous"
    gsets = [frozenset(classes[j] for j in np.flatnonzero(labels[np.argmax(group == g)])) for g in range(group[-1] + 1)]
    assert len(gsets) == N and all(s in note_of for s in gsets), f"{d}: chunks do not map onto the {N} test cases"
    idx = np.array([note_of[s] for s in gsets])[group]
    S = np.full((N, len(classes)), -np.inf, dtype=np.float32)
    np.maximum.at(S, idx, logits)
    Yn = np.zeros((N, len(classes)), dtype=np.uint8)
    Yn[idx] = labels
    return S, Yn


def tf_scores(path, classes):
    z = np.load(path)
    col = {c: j for j, c in enumerate(z["codes"])}
    assert set(col) == set(classes), f"{path}: its codes differ from labels_partition.json"
    perm = np.array([col[c] for c in classes])
    out = {}
    for s in ("dev", "test"):
        assert list(z[f"{s}_ids"]) == list(cases[s]["note_id"]), f"{path}: {s} rows are not the CSV's {s} cases in order"
        out[s] = z[f"S_{s}"][:, perm]
    return out


def metrics(S, classes, split, Y):
    m = {}
    for g in PRIMARY + SECONDARY:
        rp, apr, pk = per_case(S, Y, classes, split, g, PAPER_K.get(g))
        m[g] = {"rp": rp, "ap": apr, "pk": pk}
    return m


# ---------------------------------------------------------------- load everything
classes, systems, info = None, {}, {}
for llm, *bases in args.runs:
    seeds = {"baseline": [], "plant": []}
    dirs = []
    for base in bases:
        root = os.path.join(base, "CODIESP")
        c = json.load(open(os.path.join(root, "labels_partition.json")))["classes"]
        classes = classes or c
        assert c == classes, f"{root}: a different label space"
        b_dir, p_dir = one_dir(os.path.join(root, "*_classify_*")), one_dir(os.path.join(root, "*_plantclassify_*"))
        dirs.append({"base": base, "baseline": b_dir, "plant": p_dir})
        for name, d in (("baseline", b_dir), ("plant", p_dir)):
            S, Yn = note_scores(d, classes)
            seeds[name].append(S)
    Ytest = gold("test", classes)
    assert np.array_equal(Yn, Ytest), "saved labels differ from the CSV's test labels"
    systems[llm] = {name: [metrics(S, classes, "test", Ytest) for S in v] for name, v in seeds.items()}
    info[llm] = {"seeds": len(bases), "runs": dirs}
Ytest, Ydev = gold("test", classes), gold("dev", classes)
freq = np.array([train_freq.get(c, 0) for c in classes], dtype=np.float32)
prior = {s: metrics(np.broadcast_to(freq, (len(sets[s]), len(classes))), classes, s, gold(s, classes)) for s in ("test",)}

for llm, *paths in args.tf:
    assert llm in systems, f"--tf {llm}: no --runs for it"
    info[llm]["tf"] = {}
    for p in paths:
        mode = "few" if p.endswith("_few.npz") else "zero" if p.endswith("_zero.npz") else None
        assert mode, f"{p}: expected scores_<model>_zero.npz or scores_<model>_few.npz"
        S = tf_scores(p, classes)
        dev_all = np.nanmean(per_case(S["dev"], Ydev, classes, "dev", "all")[0])
        systems[llm][REGIME[mode]] = [metrics(S["test"], classes, "test", Ytest)]
        info[llm]["tf"][REGIME[mode]] = {"npz": p, "dev_r_precision_all": float(dev_all)}
        g = p.replace("scores_", "gen_").replace(".npz", ".json")
        if os.path.exists(g):
            gen = json.load(open(g))
            for s in ("dev", "test"):
                c = list(gen["cases"][s].values())
                info[llm]["tf"][REGIME[mode]][f"{s}_phrases_per_case"] = float(np.mean([len(x["mentions"]) for x in c]))
                info[llm]["tf"][REGIME[mode]][f"{s}_cases_without_phrases"] = int(sum(not x["mentions"] for x in c))
                info[llm]["tf"][REGIME[mode]][f"{s}_cases_cut_at_max_tokens"] = int(sum(x["new_tokens"] >= gen["max_new_tokens"] for x in c))
    tf = info[llm]["tf"]
    gens = {r: p.replace("scores_", "gen_").replace(".npz", ".json") for r, p in ((r, t["npz"]) for r, t in tf.items())}
    if len(gens) == 2 and all(os.path.exists(g) for g in gens.values()):
        # Echo check (docs/notes/README_PLANT_FEW_SHOT.md, "Errors we hit"): does TF-2 copy the examples' phrases into cases?
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from train_free_baseline import fewshot_exemplars
        ments = {r: [{m.lower() for m in x["mentions"]} for x in json.load(open(g))["cases"]["test"].values()] for r, g in gens.items()}
        echo = {}
        for k, (_, lines) in enumerate(fewshot_exemplars()):
            for ph in lines:
                echo[ph] = {r: float(np.mean([ph.lower() in s for s in ments[r]])) for r in ments}
            echo[f"example {k + 1}: 4 or more of its {len(lines)} phrases"] = {
                r: float(np.mean([sum(ph.lower() in s for ph in lines) >= 4 for s in ments[r]])) for r in ments}
        info[llm]["echo_check_test"] = echo
    best = max(tf, key=lambda r: (tf[r]["dev_r_precision_all"], r == "TF-0"))     # a tie goes to TF-0
    info[llm]["tf_chosen_on_dev"] = best
    systems[llm]["TF"] = systems[llm][best]

# ---------------------------------------------------------------- tests
W = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(args.resamples)]).astype(float)
SIGNS = rng.choice(np.array([-1.0, 1.0]), size=(args.permutations, N))


def stack(runs, g, key):
    return np.stack([r[g][key] for r in runs])                     # seeds x cases


def compare(A_runs, B_runs, g, key="rp"):
    """A minus B in group g. A and B: lists of per-seed metrics (B of length 1, or paired with A by seed)."""
    A, B = stack(A_runs, g, key), stack(B_runs, g, key)
    elig = ~np.isnan(A[0])
    assert all(np.array_equal(~np.isnan(x), elig) for x in list(A) + list(B))
    d = np.where(elig, A.mean(0) - B.mean(0), 0.0)
    e = elig.astype(float)
    diff = d.sum() / e.sum()
    boot = (W @ d) / (W @ e)
    de = d[elig]
    perm = np.abs(SIGNS[:, elig] @ de) / elig.sum()
    p = (1 + int((perm >= abs(diff) - 1e-12).sum())) / (1 + args.permutations)
    per_seed = [float(np.mean(A[s][elig]) - np.mean(B[s if len(B) == len(A) else 0][elig])) for s in range(len(A))]
    n = len(per_seed)
    half = float(t_dist.ppf(0.975, n - 1) * np.std(per_seed, ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"a": float(np.mean(A[:, elig])), "b": float(np.mean(B[:, elig])), "diff": float(diff), "cases": int(elig.sum()),
            "ci95_cases": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "p": p,
            "per_seed": per_seed, "a_ahead_in_seeds": int(sum(x > 0 for x in per_seed)), "seeds": n,
            "ci95_seeds": [float(np.mean(per_seed)) - half, float(np.mean(per_seed)) + half] if half is not None else None}


def holm(ps):
    order, m, run, adj = np.argsort(ps), len(ps), 0.0, np.empty(len(ps))
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def mean_over(runs, g, key):
    A = stack(runs, g, key)
    return float(np.nanmean(A)) if key != "pk" else float(A.mean())


result = {"csv": args.csv, "test_cases": N, "groups": {g: len(GROUPS["test"][g]) for g in PRIMARY + SECONDARY},
          "info": info, "scores": {}, "primary": {}, "secondary": {}}
for llm, sysd in systems.items():
    for name, runs in sysd.items():
        if name == "TF":
            continue
        result["scores"].setdefault(llm, {})[name] = {g: {k: mean_over(runs, g, k) for k in ("rp", "ap") + (("pk",) if g in PAPER_K else ())}
                                                     | ({"rp_per_seed": [float(np.nanmean(r[g]["rp"])) for r in runs]} if len(runs) > 1 else {})
                                                     for g in PRIMARY + SECONDARY}
result["scores"]["no model"] = {"training-frequency prior": {g: {k: mean_over([prior["test"]], g, k) for k in ("rp", "ap", "pk") if k != "pk" or g in PAPER_K}
                                                            for g in PRIMARY + SECONDARY}}

families = {"primary": ("plant", "TF"), "secondary": ("plant", "baseline")}
for fam, (a, b) in families.items():
    cells = [(llm, g) for llm in systems if b in systems[llm] for g in PRIMARY]
    res = {f"{llm}/{g}": compare(systems[llm][a], systems[llm][b], g) for llm, g in cells}
    adj = holm(np.array([r["p"] for r in res.values()])) if res else []
    for (k, r), q in zip(res.items(), adj):
        r["p_holm"] = float(q)
        r["verdict"] = ("PLANT ahead" if r["diff"] > 0 else f"{'training-free' if b == 'TF' else 'baseline'} ahead") if q < 0.05 else "not distinguishable"
    result[fam] = res
# descriptive extras: the other regime, the secondary groups, MAP and the paper's P@k against the chosen regime
extras = {}
for llm, sysd in systems.items():
    for b in ("TF-0", "TF-2", "baseline"):
        if b not in sysd:
            continue
        for g in PRIMARY + SECONDARY:
            extras[f"{llm}/{b}/{g}/rp"] = compare(sysd["plant"], sysd[b], g, "rp")
            extras[f"{llm}/{b}/{g}/ap"] = compare(sysd["plant"], sysd[b], g, "ap")
result["extras"] = extras
json.dump(result, open(os.path.join(args.out, "eval_codiesp_rq6.json"), "w"), indent=1)

# ---------------------------------------------------------------- report
f1 = lambda x: f"{100 * x:.1f}"
ci = lambda c: "—" if c is None else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
pv = lambda p: f"{p:.4f}" if p >= 1e-4 else "<0.0001"
L = [f"# PLANT against a training-free LLM on CodiEsp (RQ6), {N} test cases", "",
     "Note-level R-precision x 100. PLANT and the baseline: mean over seeds. Training-free: the regime chosen on dev.",
     "Difference = PLANT - other. 95%, cases: bootstrap over test cases, seeds held fixed. p: two-sided paired",
     "permutation test over test cases, Holm-adjusted over the 8 cells of its family.", ""]
for fam, title in (("primary", "Primary: PLANT minus the training-free pipeline"), ("secondary", "Secondary: PLANT minus the baseline (seeds paired)")):
    L += [f"## {title}", "", "| LLM | Codes | Other | PLANT | Difference | 95%, cases | p (Holm) | PLANT ahead in seeds | 95%, seeds | Verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in result[fam].items():
        llm, g = k.split("/")
        L.append(f"| {llm} | {g} ({len(GROUPS['test'][g])} codes, {r['cases']} cases) | {f1(r['b'])} | {f1(r['a'])} | {100 * r['diff']:+.1f} | "
                 f"{ci(r['ci95_cases'])} | {pv(r['p_holm'])} | {r['a_ahead_in_seeds']} of {r['seeds']} | {ci(r['ci95_seeds'])} | {r['verdict']} |")
    L.append("")
L += ["## All systems (note-level R-precision / MAP)", "", "| LLM | System | " + " | ".join(PRIMARY + SECONDARY) + " |",
      "|---|---|" + "---|" * len(PRIMARY + SECONDARY)]
for llm, sc in result["scores"].items():
    for name, gs in sc.items():
        tag = f"{name} (chosen on dev)" if llm in info and info[llm].get("tf_chosen_on_dev") == name else name
        L.append(f"| {llm} | {tag} | " + " | ".join(f"{f1(gs[g]['rp'])} / {f1(gs[g]['ap'])}" for g in PRIMARY + SECONDARY) + " |")
L += ["", "## The paper's P@k (P@1 never seen, P@5 1-7, P@8 8+, P@15 all; over all test cases)", "",
      "| LLM | System | " + " | ".join(PRIMARY) + " |", "|---|---|" + "---|" * len(PRIMARY)]
for llm, sc in result["scores"].items():
    for name, gs in sc.items():
        if "pk" in gs["all"]:
            L.append(f"| {llm} | {name} | " + " | ".join(f1(gs[g]["pk"]) for g in PRIMARY) + " |")
L += ["", "## Training-free runs", "", "| LLM | Regime | Dev R-precision, all codes | Phrases per case (test) | Test cases without phrases | Cut at max tokens (test) |",
      "|---|---|---|---|---|---|"]
for llm, i in info.items():
    for r, t in i.get("tf", {}).items():
        L.append(f"| {llm} | {r}{' (chosen)' if r == i['tf_chosen_on_dev'] else ''} | {f1(t['dev_r_precision_all'])} | "
                 f"{t.get('test_phrases_per_case', float('nan')):.1f} | {t.get('test_cases_without_phrases', '—')} | {t.get('test_cases_cut_at_max_tokens', '—')} |")
for llm, i in info.items():
    if "echo_check_test" in i:
        L += ["", f"## Echo check, {llm}: share of test cases whose phrases include each example phrase", "",
              "| Example phrase | TF-0 | TF-2 |", "|---|---|---|"]
        L += [f"| {ph} | {100 * v.get('TF-0', float('nan')):.1f}% | {100 * v.get('TF-2', float('nan')):.1f}% |" for ph, v in i["echo_check_test"].items()]
open(os.path.join(args.out, "eval_codiesp_rq6.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
