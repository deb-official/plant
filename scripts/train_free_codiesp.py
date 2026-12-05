#!/usr/bin/env python3
"""Training-free extract-then-link baseline on CodiEsp (RQ6 of the paper, on public data).

    python3 train_free_codiesp.py --model mistralai/Mistral-7B-Instruct-v0.3 --mode zero
    python3 train_free_codiesp.py --model meta-llama/Llama-3.1-8B-Instruct --mode few

The pipeline of train_free_baseline.py, which produced the paper's training-free numbers on MIMIC-IV-few,
run on CodiEsp's dev and test cases:
  1. Extract. An off-the-shelf instruction-tuned LLM lists every diagnosis and procedure of a case as short
     phrases, one per line. It is not shown the label set. --mode zero: the instruction only; --mode few:
     the instruction and the paper's two hand-authored generic examples. Greedy decoding.
  2. Link. SapBERT embeds every phrase and every code description (the [CLS] vector, normalised).
  3. Score. A code's score in a case is the cosine similarity of its best-matching phrase. This gives a
     dense cases x codes score matrix for dev and for test, which eval_codiesp_rq6.py scores exactly as it
     scores the trained models.

Differences from the MIMIC script:
  - The instruction says "clinical case report" where it said "hospital discharge summary", and the
    examples and the case are introduced as "Clinical case:" instead of "Discharge summary:". The two
    examples themselves are the paper's.
  - The prompt is tokenised without a second BOS token (the chat template already starts with one).
  - Cases are generated in batches (left padding), shortest first.
  - Descriptions: the official CodiEsp code lists (Zenodo record 3706838, CC BY 4.0), English column.
    878 of the 3,427 codes have no English description there: 529 partial ICD-10-PCS codes (four
    characters, e.g. 0DB6) and 349 ICD-10-CM categories or codes with placeholder X's (e.g. T81.4XX).
    For an ICD-10-CM code, trailing placeholder X's are dropped first; then the code is represented by
    (a) the description of the code that remains, else (b) the mean embedding of the descriptions of all
    the codes below it in the same list (0DB6: every 0DB6xxx code), else (c) its nearest ancestor's
    description. A code with none of these is never linked (score -2, below every cosine).
  - Dev cases are scored too, so that eval_codiesp_rq6.py can choose the prompting regime on dev.
Besides the code lists, the script reads only the cases' text and the label space (the CSV's 3,427 codes,
the columns of the trained models). No training note, label or code frequency enters the scores.

Outputs in --cache_dir: gen_<model>_<mode>.json (raw generations and parsed phrases per case),
scores_<model>_<mode>.npz (S_dev and S_test, rows in CSV order, with the case ids and the codes),
code_emb.npz and code_descriptions.json (how each code was described).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_free_baseline import SAPBERT, fewshot_exemplars, is_junk as is_junk_mimic  # the paper's pipeline

CODES_URL = "https://zenodo.org/records/3706838/files/codiesp_codes.zip?download=1"
CODES_ZIP_MD5 = "531d29c58447e86820517a5a0c437a2d"   # as published by Zenodo for codiesp_codes.zip (version 1.1)
USER_AGENT = "plant-codiesp-builder/1.0"              # Zenodo rejects browser-like agents from cloud address ranges

INSTR = (
    "You are an expert clinical coder. Read the clinical case report and "
    "list EVERY distinct medical condition (diagnosis) AND every procedure or "
    "operation documented for this patient. Write one item per line as a short "
    "clinical phrase (the kind of term a coder would look up in an index). "
    "Include both diagnoses and procedures. Do NOT output codes, numbers, or "
    "explanations -- only the phrases, one per line."
)


def make_prompt(text, mode, tok, note_chars=16000):
    note = re.sub(r"\s+", " ", str(text))[:note_chars]
    if mode == "few":
        msg = INSTR + "\n\nHere are worked examples of the task:\n"
        for example, lines in fewshot_exemplars():
            msg += "\nClinical case:\n\"\"\"\n" + example + "\n\"\"\"\nList:\n" + "\n".join(lines) + "\n"
        msg += "\nNow do the same for the following clinical case.\n\nClinical case:\n\"\"\"\n" + note + "\n\"\"\"\nList:"
    else:
        msg = INSTR + "\n\nClinical case:\n\"\"\"\n" + note + "\n\"\"\"\nList:"
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)


def is_junk(m):
    low = m.lower()
    return is_junk_mimic(m) or "clinical case" in low or "case report" in low


def parse_mentions(text, cap=60):
    """As in train_free_baseline.py: one phrase per line, list markers stripped, preambles dropped, deduplicated."""
    out, seen = [], set()
    for ln in text.splitlines():
        ln = re.sub(r"^[\-\*•\d\.\)\s]+", "", ln.strip()).strip(" .;:-")
        if not ln or len(ln) < 3 or is_junk(ln):
            continue
        if ln.lower() not in seen:
            seen.add(ln.lower())
            out.append(ln)
    return out[:cap]


def tag(model_id):
    return model_id.split("/")[-1].replace(".", "-")


def load_cases(csv):
    df = pd.read_csv(csv)
    classes = sorted({c for x in df["labels"].astype(str) for c in x.split(";") if c})
    proc = {c for x in df["icd10_proc"].fillna("").astype(str) for c in x.split(";") if c}
    return df, classes, proc


# ---------------------------------------------------------------- code descriptions
def code_lists(d):
    """Paths of codiesp-D_codes.tsv and codiesp-P_codes.tsv under d, downloading the archive if they are missing."""
    paths = [os.path.join(d, "codiesp_codes", f"codiesp-{k}_codes.tsv") for k in "DP"]
    if not all(map(os.path.exists, paths)):
        os.makedirs(d, exist_ok=True)
        z = os.path.join(d, "codiesp_codes.zip")
        if not os.path.exists(z):
            req = urllib.request.Request(CODES_URL, headers={"User-Agent": USER_AGENT})
            part = f"{z}.part{os.getpid()}"                  # several runs may start at once
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
                f.write(r.read())
            os.replace(part, z)
        got = hashlib.md5(open(z, "rb").read()).hexdigest()
        assert got == CODES_ZIP_MD5, f"{z}: MD5 {got}, expected {CODES_ZIP_MD5}"
        with zipfile.ZipFile(z) as zf:
            for member in ("codiesp_codes/codiesp-D_codes.tsv", "codiesp_codes/codiesp-P_codes.tsv"):
                tmp = os.path.join(d, f"tmp{os.getpid()}")
                zf.extract(member, tmp)
                os.makedirs(os.path.join(d, "codiesp_codes"), exist_ok=True)
                os.replace(os.path.join(tmp, member), os.path.join(d, member))
                os.rmdir(os.path.join(tmp, "codiesp_codes"))
                os.rmdir(tmp)
    return dict(zip("DP", paths))


def describe_codes(classes, proc, codes_dir):
    """For every code: (how, [English texts]); how is own, own-without-X, below, above or none."""
    T = {}
    for kind, path in code_lists(codes_dir).items():
        t = pd.read_csv(path, sep="\t", header=None, names=["code", "es", "en"], dtype=str, quoting=3,
                        keep_default_na=False, on_bad_lines="skip")
        for c, en in zip(t["code"].str.strip().str.upper(), t["en"].str.strip()):
            T[(kind, c.replace(".", ""))] = en
    below = defaultdict(list)
    for (kind, key), en in T.items():
        if en:
            for n in range(1, len(key)):
                below[(kind, key[:n])].append(en)
    out = []
    for c in classes:
        kind = "P" if c in proc else "D"
        key = c.replace(".", "").upper()
        stem = key.rstrip("X") if kind == "D" else key      # X is a placeholder only in ICD-10-CM
        if T.get((kind, key)):
            out.append(("own", [T[(kind, key)]]))
        elif stem != key and T.get((kind, stem)):
            out.append(("own-without-X", [T[(kind, stem)]]))
        elif below.get((kind, stem)):
            out.append(("below", sorted(set(below[(kind, stem)]))))
        else:
            anc = next((T[(kind, stem[:n])] for n in range(len(stem) - 1, 0, -1) if T.get((kind, stem[:n]))), None)
            out.append(("above", [anc]) if anc else ("none", []))
    return out


# ---------------------------------------------------------------- SapBERT
def sapbert():
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = AutoModel.from_pretrained(SAPBERT).to(dev).eval()
    return AutoTokenizer.from_pretrained(SAPBERT), (mdl.half() if dev == "cuda" else mdl), dev


def encode(texts, sb, batch=256, max_length=64):
    import torch
    tok, mdl, dev = sb
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(dev)
            cls = mdl(**enc).last_hidden_state[:, 0, :].float()       # [CLS], the SapBERT convention
            out.append(torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 768), np.float32)


def code_embeddings(classes, proc, a, sb):
    path = os.path.join(a.cache_dir, "code_emb.npz")
    if os.path.exists(path):
        z = np.load(path)
        if list(z["codes"]) == classes:
            return z["E"], z["how"]
    desc = describe_codes(classes, proc, a.codes_dir)
    texts, owner = [], []
    for j, (_, ts) in enumerate(desc):
        texts += ts
        owner += [j] * len(ts)
    X = encode(texts, sb, max_length=64)
    E = np.zeros((len(classes), X.shape[1]), np.float32)
    np.add.at(E, np.array(owner), X)                    # several descriptions: their mean direction
    norm = np.linalg.norm(E, axis=1, keepdims=True)
    E = np.where(norm > 0, E / np.maximum(norm, 1e-12), 0.0).astype(np.float32)
    how = np.array([h for h, _ in desc])
    np.savez(path, E=E, how=how, codes=np.array(classes))
    json.dump({c: {"how": h, "n_descriptions": len(ts), "descriptions": ts[:10]} for c, (h, ts) in zip(classes, desc)},
              open(os.path.join(a.cache_dir, "code_descriptions.json"), "w"), indent=1)
    print("code descriptions:", dict(Counter(how)), flush=True)
    return E, how


# ---------------------------------------------------------------- extraction
def extract(a, df):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    rows = df[df.split.isin(a.splits)]
    if a.limit:
        rows = rows.groupby("split", sort=False).head(a.limit)
    prompts = {n: make_prompt(t, a.mode, tok) for n, t in zip(rows.note_id, rows.text)}
    length = {n: len(tok(p, add_special_tokens=False)["input_ids"]) for n, p in prompts.items()}
    order = sorted(prompts, key=lambda n: (length[n], n))
    out, t0 = {}, time.time()
    for b in range(0, len(order), a.batch):
        ids = order[b:b + a.batch]
        enc = tok([prompts[n] for n in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = mdl.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, temperature=None, top_p=None,
                               pad_token_id=tok.pad_token_id)
        for k, n in enumerate(ids):
            new = gen[k, enc["input_ids"].shape[1]:]
            txt = tok.decode(new, skip_special_tokens=True)
            out[n] = {"mentions": parse_mentions(txt), "raw": txt, "prompt_tokens": length[n],
                      "new_tokens": int((new != tok.pad_token_id).sum())}
        print(f"[{min(b + a.batch, len(order))}/{len(order)}] {time.time() - t0:.0f}s; e.g. {out[ids[0]]['mentions'][:4]}", flush=True)
    split_of = dict(zip(rows.note_id, rows.split))
    res = {"model": a.model, "mode": a.mode, "max_new_tokens": a.max_new_tokens, "batch": a.batch,
           "seconds": round(time.time() - t0, 1), "transformers": transformers.__version__, "torch": torch.__version__,
           "example_prompt": prompts[order[0]],
           "cases": {s: {n: out[n] for n in rows.note_id if split_of[n] == s} for s in a.splits}}
    path = os.path.join(a.cache_dir, f"gen_{tag(a.model)}_{a.mode}.json")
    json.dump(res, open(path, "w"), indent=1)
    for s in a.splits:
        c = res["cases"][s].values()
        print(f"{s}: {len(c)} cases, {np.mean([len(x['mentions']) for x in c]):.1f} phrases per case, "
              f"{sum(not x['mentions'] for x in c)} with none, {sum(x['new_tokens'] >= a.max_new_tokens for x in c)} "
              f"stopped at {a.max_new_tokens} tokens", flush=True)
    print("saved", path)


# ---------------------------------------------------------------- scoring
def r_precision(S, Y):
    R = Y.sum(1)
    order = np.argsort(-S, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(Y, order, 1), 1)
    ok = R > 0
    return float(np.mean(cum[ok, R[ok] - 1] / R[ok]))


def score(a, df, classes, proc):
    sb = sapbert()
    E, how = code_embeddings(classes, proc, a, sb)
    linked = how != "none"
    g = json.load(open(os.path.join(a.cache_dir, f"gen_{tag(a.model)}_{a.mode}.json")))
    col = {c: j for j, c in enumerate(classes)}
    res = {"codes": np.array(classes)}
    for s in a.splits:
        ids = [n for n in df[df.split == s].note_id if n in g["cases"][s]]
        per = [g["cases"][s][n]["mentions"] for n in ids]
        flat = [m for p in per for m in p]
        ends = np.cumsum([len(p) for p in per])
        M = encode(flat, sb, max_length=32)
        S = np.full((len(ids), len(classes)), -2.0, np.float32)
        for i, (b, e) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
            if e > b:
                S[i, linked] = (M[b:e] @ E[linked].T).max(axis=0)
        res[f"S_{s}"], res[f"{s}_ids"] = S, np.array(ids)
        if s == "dev":                                    # test is scored once, by eval_codiesp_rq6.py
            lab = df.set_index("note_id").loc[ids, "labels"].astype(str)
            Y = np.zeros_like(S, dtype=np.int64)
            for i, x in enumerate(lab):
                Y[i, [col[c] for c in x.split(";") if c]] = 1
            print(f"dev: R-precision over all {len(classes)} codes {100 * r_precision(S, Y):.1f} "
                  f"({len(ids)} cases; the evaluation restricts it to each code group)", flush=True)
    path = os.path.join(a.cache_dir, f"scores_{tag(a.model)}_{a.mode}.npz")
    np.savez_compressed(path, **res)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id of an off-the-shelf instruction-tuned LLM")
    ap.add_argument("--mode", choices=["zero", "few"], required=True, help="prompting regime: 0 or 2 in-context examples")
    ap.add_argument("--do", choices=["extract", "score", "all"], default="all")
    ap.add_argument("--csv", default=os.path.expanduser("~/.xcube/data/codiesp/codiesp_icd10_full.csv"))
    ap.add_argument("--codes_dir", default=os.path.expanduser("~/.xcube/data/codiesp_codes"))
    ap.add_argument("--cache_dir", default="./train_free_cache_codiesp")
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases of each split (a smoke test)")
    a = ap.parse_args()
    a.splits = a.splits.split(",")
    os.makedirs(a.cache_dir, exist_ok=True)
    df, classes, proc = load_cases(a.csv)
    if a.do in ("extract", "all"):
        extract(a, df)
    if a.do in ("score", "all"):
        score(a, df, classes, proc)
