#!/usr/bin/env python3
"""Training-free extract-then-link baseline on EURLEX57K (RQ6 on a second public dataset).

    python3 train_free_eurlex.py --model Qwen/Qwen3-8B --mode zero
    python3 train_free_eurlex.py --model Qwen/Qwen3-8B --mode few

The pipeline of train_free_codiesp.py (itself the paper's train_free_baseline.py), with the domain-specific parts
replaced for EU legislation and EUROVOC:
  1. Extract. An off-the-shelf instruction-tuned LLM lists every subject of a legal act as short index terms, one
     per line. It is not shown the label set. --mode zero: the instruction only; --mode few: the instruction and
     two hand-authored generic examples (written for this script, not taken from the corpus). Greedy decoding.
     Qwen3's chat template is used with thinking off (enable_thinking=False), so the model answers directly.
  2. Link. A general-purpose sentence encoder embeds every term and every label's EUROVOC title (eurovoc_labels.tsv
     from create_eurlex57k.py), L2-normalised. SapBERT, the paper's linker, is a biomedical model, so it is replaced by
     general-domain ones: all-mpnet-base-v2, bge-large-en-v1.5 and e5-large-v2 are all scored, and the evaluation
     chooses the regime and the linker together on dev. PLANT-D's head reads the same titles.
  3. Score. A label's score in a document is the cosine similarity of its best-matching term (-2 when the LLM
     returned no term), giving a dense documents x labels matrix for dev and test, scored by eval_eurlex_rq6.py
     exactly as the trained models are.
The text is the CSV's (the same 510-token prefix the trained models read). Besides the label titles, the script
reads only the documents' text and the label space; no training document, label or label frequency enters the
scores.

Outputs in --cache_dir: gen_<model>_<mode>.json (raw generations, parsed terms, the prompt examples),
scores_<model>_<mode>__<linker>.npz (S_dev and S_test, rows in CSV order of each split, with doc ids and labels),
label_emb__<linker>.npz.
"""
import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

INSTR = (
    "You are an expert indexer at the Publications Office of the European Union. Read the EU legal act and "
    "list EVERY distinct subject it deals with: the products, sectors and activities, countries and regions, "
    "organisations and bodies, policies, and legal, economic or social concepts it concerns. Write one item per "
    "line as a short index term of one to four words (the kind of term an indexer would look up in a thesaurus). "
    "Do NOT output codes, numbers, dates, article references or explanations -- only the terms, one per line."
)

# Two short, invented acts (not from EURLEX57K), illustrating the FORMAT: terms of different kinds, no references.
EXAMPLES = [
    ("Commission Regulation laying down detailed rules for the application of an aid scheme for the private "
     "storage of olive oil in Spain, Greece and Italy. Whereas the market situation for olive oil has deteriorated "
     "and prices have fallen below the trigger threshold; whereas operators should be able to conclude storage "
     "contracts with the intervention agencies for a period of 180 days; the Management Committee for Olive Oil has "
     "delivered a favourable opinion.",
     ["olive oil", "private storage", "aid scheme", "intervention agency", "market prices", "Spain", "Greece", "Italy"]),
    ("Council Decision on the conclusion of an agreement between the European Community and the Republic of Chile "
     "on the mutual recognition of certificates for seafarers. Whereas the agreement facilitates the employment of "
     "seafarers holding certificates issued by the other party and contributes to maritime safety; the agreement is "
     "approved on behalf of the Community and the President of the Council is authorised to sign it.",
     ["international agreement", "Chile", "seafarer", "professional qualifications", "mutual recognition",
      "maritime safety"]),
]
# whole-line junk (preambles and labels of the list itself); terms that merely contain such words are kept
JUNK_LINES = {"eu legal act", "legal act", "the act", "index term", "index terms", "subject", "subjects", "list", "terms",
              "the eu legal act", "terms:", "list:"}
JUNK_PREFIXES = ("here are", "here is", "the following", "list of", "note:", "legal act:", "index terms:", "subjects:")
ENCODERS = {"mpnet": "sentence-transformers/all-mpnet-base-v2", "bge-large": "BAAI/bge-large-en-v1.5",
            "e5-large": "intfloat/e5-large-v2"}


def make_prompt(text, mode, tok):
    doc = re.sub(r"\s+", " ", str(text))
    if mode == "few":
        msg = INSTR + "\n\nHere are worked examples of the task:\n"
        for example, lines in EXAMPLES:
            msg += "\nLegal act:\n\"\"\"\n" + example + "\n\"\"\"\nList:\n" + "\n".join(lines) + "\n"
        msg += "\nNow do the same for the following legal act.\n\nLegal act:\n\"\"\"\n" + doc + "\n\"\"\"\nList:"
    else:
        msg = INSTR + "\n\nLegal act:\n\"\"\"\n" + doc + "\n\"\"\"\nList:"
    kwargs = {"enable_thinking": False} if "qwen3" in tok.name_or_path.lower() else {}
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, **kwargs)


def parse_terms(text, cap=60):
    """One term per line, list markers stripped, preambles and empty thinking blocks dropped, deduplicated."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    out, seen = [], set()
    for ln in text.splitlines():
        ln = re.sub(r"^[\-\*•\d\.\)\s]+", "", ln.strip()).strip(" .;:-\"'")
        low = ln.lower()
        if not ln or len(ln) < 2 or len(ln.split()) > 8 or low in JUNK_LINES or low.startswith(JUNK_PREFIXES):
            continue
        if low not in seen:
            seen.add(low)
            out.append(ln)
    return out[:cap]


def tag(model_id):
    return model_id.split("/")[-1].replace(".", "-")


def load(a):
    df = pd.read_csv(a.csv)
    classes = sorted({c for x in df["labels"].astype(str) for c in x.split(";") if c})
    titles = {}
    for line in open(a.labels, encoding="utf-8"):
        k, v = line.rstrip("\n").split("\t", 1)
        titles[k] = v
    missing = [c for c in classes if c not in titles]
    assert not missing, f"{len(missing)} labels without a title, e.g. {missing[:5]}"
    return df, classes, titles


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
    prompts = {n: make_prompt(t, a.mode, tok) for n, t in zip(rows.doc_id, rows.text)}
    length = {n: len(tok(p, add_special_tokens=False)["input_ids"]) for n, p in prompts.items()}
    order = sorted(prompts, key=lambda n: (length[n], n))
    out, t0 = {}, time.time()
    for b in range(0, len(order), a.batch):
        ids = order[b:b + a.batch]
        enc = tok([prompts[n] for n in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = mdl.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, temperature=None, top_p=None,
                               top_k=None, pad_token_id=tok.pad_token_id)
        for k, n in enumerate(ids):
            new = gen[k, enc["input_ids"].shape[1]:]
            txt = tok.decode(new, skip_special_tokens=True)
            out[n] = {"mentions": parse_terms(txt), "raw": txt, "prompt_tokens": length[n],
                      "new_tokens": int((new != tok.pad_token_id).sum())}
        if (b // a.batch) % 10 == 0 or b + a.batch >= len(order):
            print(f"[{min(b + a.batch, len(order))}/{len(order)}] {time.time() - t0:.0f}s; e.g. {out[ids[0]]['mentions'][:5]}", flush=True)
    split_of = dict(zip(rows.doc_id, rows.split))
    res = {"model": a.model, "mode": a.mode, "max_new_tokens": a.max_new_tokens, "batch": a.batch,
           "seconds": round(time.time() - t0, 1), "transformers": transformers.__version__, "torch": torch.__version__,
           "instruction": INSTR, "examples": EXAMPLES if a.mode == "few" else [], "example_prompt": prompts[order[0]],
           "cases": {s: {n: out[n] for n in rows.doc_id if split_of[n] == s} for s in a.splits}}
    path = os.path.join(a.cache_dir, f"gen_{tag(a.model)}_{a.mode}.json")
    json.dump(res, open(path, "w"), indent=1)
    for s in a.splits:
        c = res["cases"][s].values()
        print(f"{s}: {len(c)} documents, {np.mean([len(x['mentions']) for x in c]):.1f} terms per document, "
              f"{sum(not x['mentions'] for x in c)} with none, {sum(x['new_tokens'] >= a.max_new_tokens for x in c)} "
              f"stopped at {a.max_new_tokens} tokens", flush=True)
    print("saved", path)


def encoder(name):
    import torch
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")
    enc.plant_prefix = "query: " if "e5" in name.lower() else ""     # e5: "query: " on both sides for symmetric similarity
    return enc


def encode(texts, enc):
    if not texts:
        return np.zeros((0, enc.get_sentence_embedding_dimension()), np.float32)
    texts = [enc.plant_prefix + t for t in texts]
    return np.asarray(enc.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True), np.float32)


def r_precision(S, Y):
    R = Y.sum(1)
    order = np.argsort(-S, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(Y, order, 1), 1)
    ok = R > 0
    return float(np.mean(cum[ok, R[ok] - 1] / R[ok]))


def score(a, df, classes, titles, enc_tag):
    enc = encoder(ENCODERS[enc_tag])
    path = os.path.join(a.cache_dir, f"label_emb__{enc_tag}.npz")
    if os.path.exists(path) and list(np.load(path)["labels"]) == classes:
        E = np.load(path)["E"]
    else:
        E = encode([titles[c] for c in classes], enc)
        np.savez(path, E=E, labels=np.array(classes), encoder=np.array(ENCODERS[enc_tag]))
    g = json.load(open(os.path.join(a.cache_dir, f"gen_{tag(a.model)}_{a.mode}.json")))
    col = {c: j for j, c in enumerate(classes)}
    res = {"codes": np.array(classes), "encoder": np.array(ENCODERS[enc_tag])}
    for s in a.splits:
        ids = [n for n in df[df.split == s].doc_id if n in g["cases"][s]]
        per = [g["cases"][s][n]["mentions"] for n in ids]
        flat = [m for p in per for m in p]
        ends = np.cumsum([len(p) for p in per])
        M = encode(flat, enc)
        S = np.full((len(ids), len(classes)), -2.0, np.float32)
        for i, (b, e) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
            if e > b:
                S[i] = (M[b:e] @ E.T).max(axis=0)
        res[f"S_{s}"], res[f"{s}_ids"] = S, np.array(ids)
        if s == "dev":                                    # test is scored once, by eval_eurlex_rq6.py
            lab = df.set_index("doc_id").loc[ids, "labels"].astype(str)
            Y = np.zeros_like(S, dtype=np.int64)
            for i, x in enumerate(lab):
                Y[i, [col[c] for c in x.split(";") if c]] = 1
            print(f"dev, {enc_tag}: R-precision over all {len(classes)} labels {100 * r_precision(S, Y):.1f} ({len(ids)} documents)", flush=True)
    out = os.path.join(a.cache_dir, f"scores_{tag(a.model)}_{a.mode}__{enc_tag}.npz")
    np.savez_compressed(out, **res)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id of an off-the-shelf instruction-tuned LLM")
    ap.add_argument("--mode", choices=["zero", "few"], required=True, help="prompting regime: 0 or 2 in-context examples")
    ap.add_argument("--do", choices=["extract", "score", "all"], default="all")
    ap.add_argument("--csv", default=os.path.expanduser("~/.xcube/data/eurlex57k/eurlex57k_full.csv"))
    ap.add_argument("--labels", default=os.path.expanduser("~/.xcube/data/eurlex57k/eurovoc_labels.tsv"))
    ap.add_argument("--encoders", default="mpnet,bge-large,e5-large",
                    help="linkers to score with (" + ", ".join(f"{k}: {v}" for k, v in ENCODERS.items()) + "); the evaluation "
                    "chooses the regime and the linker together on dev")
    ap.add_argument("--cache_dir", default=os.path.expanduser("~/tf_eurlex"))
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="documents per split (0 = all); for smoke tests")
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    df, classes, titles = load(a)
    if a.do in ("extract", "all"):
        extract(a, df)
    if a.do in ("score", "all"):
        for enc_tag in a.encoders.split(","):
            score(a, df, classes, titles, enc_tag)
