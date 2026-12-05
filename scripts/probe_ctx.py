"""PLANT-D forward-only probe of the contextual description match (GPU, no training; dev only).

    cd ~/plant/scripts && python3 probe_ctx.py --stage4 STAGE4_DIR --stage5_preds STORED_STAGE5_DIR \
        --out OUT.json [--model mistralai/Mistral-7B-Instruct-v0.3] [--layers 8,12,16,20,24,28,-1] \
        [--powers 2,4,8] [--batch 8] [--work DIR]

From one seed's stored Stage 4 output (the LTR model that Stage 5 starts from):
1. Contextual match. For every dev chunk and description key k (build_desc_keys.py), at each layer,
   M_k = max over the chunk's real positions t of relu(cos(h_t - c, g_k - c)): h_t is the note token's
   hidden state, g_k the hidden state of key k's token in its code's lowercased description, run as
   [BOS] description [EOS] (mean over the token's positions; for a code that borrows its tokens, mean
   over up to 8 descendants whose description has the token, in code-table order), c the mean hidden
   state of the real tokens of the first 64 training chunks. Real = attention mask without BOS and EOS.
2. The PLANT-D rule (kappa 1, gamma 1) on the stored Stage 5 dev chunk logits, with the exact match
   (m = present in the note) and with the contextual match (m = max(present, M^p)); note-level
   R-precision x 100 by code group, as the design's dev probe.
3. The planted attention as Stage 5 starts it (softmax over all 512 positions of h_last . q_c, padding
   included): mean entropy, effective number of positions exp(entropy), largest weight, and mass on
   padding, by code group (training notes: 0, 1, 2-7, 8+).
Uses the pipeline's own get_data / sample_df_with_full_label_coverage / preprocess_data /
load_base_model_and_tokenizer, so dev chunks come in the stored predictions' order (checked).
Reads training notes (keys, centring) and dev notes and labels only.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as ssp
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multilabel_classify as mc                                  # noqa: E402
from build_desc_keys import DEFAULT_CODES_DIR, build_keys, note_presence   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage4", required=True)
ap.add_argument("--stage5_preds", required=True, help="dir with the stored Stage 5 preds_dev_{logits,labels,note_ids}.npy")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
ap.add_argument("--layers", default="8,12,16,20,24,28,-1")
ap.add_argument("--powers", default="2,4,8")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--codes_dir", default=DEFAULT_CODES_DIR)
ap.add_argument("--work", default=os.path.expanduser("~/probe_work"))
args = ap.parse_args()
LAYERS = [int(x) for x in args.layers.split(",")]
POWERS = [float(x) for x in args.powers.split(",")]
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

# ---- data, exactly as multilabel_classify.main builds it ------------------------------------------
source = mc.untar_xxx(mc.XURLs.CODIESP)
data = "codiesp_icd10_full"
csv_path = mc.join_path_file(data, source, ext=".csv")
df = mc.get_data(source, data)
df = mc.sample_df_with_full_label_coverage(df, frac=1.0, max_attempts=10, random_seed=mc.random_seed, strict_label_coverage=True)
model, tok = mc.load_base_model_and_tokenizer(args.stage4, model_name=args.model, hf_token=None)
model.eval()
os.makedirs(args.work, exist_ok=True)
dataset, icd_codes, mlb, rare_labels, not_rare_labels, zero_labels = mc.preprocess_data(
    df, tok, base_dir=args.work, max_length=512, rare_threshold=8, label_space="label")
classes = [str(c) for c in icd_codes]
L = len(classes)
dev = dataset["test"]
with dev.formatted_as(None):
    dev_labels = np.asarray(dev["labels"], dtype=np.uint8)
    dev_notes = np.asarray(dev["note_id"], dtype=np.int64)
st_lg = np.load(os.path.join(args.stage5_preds, "preds_dev_logits.npy")).astype(np.float32)
st_lb = np.load(os.path.join(args.stage5_preds, "preds_dev_labels.npy")).astype(np.uint8)
st_nt = np.load(os.path.join(args.stage5_preds, "preds_dev_note_ids.npy")).astype(np.int64)
assert st_lg.shape == (len(dev), L), (st_lg.shape, len(dev), L)
assert np.array_equal(st_lb, dev_labels) and np.array_equal(st_nt, dev_notes), "dev chunks are not in the stored order"
log(f"dev chunks {len(dev)} aligned with the stored Stage 5 predictions; codes {L}")

keys = build_keys(csv_path, classes, tok, args.codes_dir)
K = len(keys["key_code"])
present_notes = note_presence(df["text"].astype(str).tolist(), tok, keys["key_tok"])     # (notes, K)
P = present_notes[dev_notes].astype(np.float32)                                         # (chunks, K)
n = np.asarray(keys["n_train"])
lam = (n / (n + 1.0)).astype(np.float32)
S = ssp.csr_matrix((keys["key_w"], (np.arange(K), keys["key_code"])), shape=(K, L))   # key -> code
log(f"keys {K}, s_D {keys['s_D']:.3f}")

dev_device = next(model.ground_model.parameters()).device
gm = model.ground_model.get_base_model().model     # the transformer under the LoRA'd causal LM, without its lm_head
Q = model.label_embeddings.weight.detach().float().to(dev_device)                      # (L, H)


def hidden(ids, am):
    # hidden_states[-1] is the final-norm output, the same tensor LTRModel.forward uses as hidden_states
    with torch.no_grad():
        return gm(input_ids=ids.to(dev_device), attention_mask=am.to(dev_device), output_hidden_states=True).hidden_states


def real_mask(am):
    r = am.clone().bool()
    r[:, 0] = False
    r[torch.arange(len(am)), am.sum(1) - 1] = False
    return r


# ---- centre: mean hidden state of the real tokens of 64 training chunks --------------------------------
train = dataset["train"]
with train.formatted_as("torch", columns=["input_ids", "attention_mask"]):
    ids, am = train[:64]["input_ids"], train[:64]["attention_mask"]
sums = {l: 0.0 for l in LAYERS}
cnt = 0
for i in range(0, 64, args.batch):
    hs = hidden(ids[i:i + args.batch], am[i:i + args.batch])
    r = real_mask(am[i:i + args.batch]).to(dev_device)
    for l in LAYERS:
        sums[l] = sums[l] + (hs[l].float() * r[..., None]).sum((0, 1))
    cnt += int(r.sum())
center = {l: (sums[l] / cnt) for l in LAYERS}
log(f"centre from 64 training chunks, {cnt} real tokens")

# ---- key states: each key's token in its code's lowercased description -----------------------------
own, borrowed = keys["own_description"], keys["borrowed_descriptions"]
enc = lambda text: tok(text.lower(), add_special_tokens=False)["input_ids"]
need = {}                         # text -> set of token ids whose state is needed
plan = []                         # per key: list of texts to average
for k in range(K):
    j, u = int(keys["key_code"][k]), int(keys["key_tok"][k])
    if own[j]:
        texts = [own[j]]
    else:
        texts = [e for e in borrowed[j] if u in set(enc(e))][:8]
    assert texts, f"key {k} (code {classes[j]}, token {u}) has no description text"
    plan.append(texts)
    for t in texts:
        need.setdefault(t, set()).add(u)
texts = sorted(need)
bos, eos = tok.bos_token_id, tok.eos_token_id
state = {}                        # (text, token) -> {layer: tensor}
for i in range(0, len(texts), 32):
    batch = texts[i:i + 32]
    seqs = [[bos] + enc(t) + [eos] for t in batch]
    T = max(map(len, seqs))
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    am = torch.zeros(len(seqs), T, dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s)
        am[b, :len(s)] = 1
    hs = hidden(ids, am)
    for b, t in enumerate(batch):
        s = torch.tensor(seqs[b])
        for u in need[t]:
            pos = (torch.nonzero(s[1:-1] == u).flatten() + 1).to(dev_device)
            assert len(pos), (t, u)
            state[(t, u)] = {l: hs[l][b, pos].float().mean(0).to(torch.bfloat16).cpu() for l in LAYERS}
    del hs
G = {}
for l in LAYERS:
    rows = [torch.stack([state[(t, int(keys["key_tok"][k]))][l].float() for t in plan[k]]).mean(0) for k in range(K)]
    G[l] = F.normalize(torch.stack(rows).to(dev_device) - center[l], dim=-1).to(torch.bfloat16)          # (K, H)
del state
log(f"key states from {len(texts)} description texts")

# ---- dev chunks: contextual match per layer, planted attention ---------------------------------------
M = {l: np.zeros((len(dev), K), np.float16) for l in LAYERS}
band = np.select([n == 0, n == 1, n <= 7], [0, 1, 2], 3)
BANDS = ["never seen", "seen once", "seen 2-7", "seen 8+"]
att = {b: {"entropy": 0.0, "eff_positions": 0.0, "max_weight": 0.0, "pad_mass": 0.0, "count": 0} for b in BANDS}
band_t = torch.as_tensor(band, device=dev_device)
with dev.formatted_as("torch", columns=["input_ids", "attention_mask"]):
    for i in range(0, len(dev), args.batch):
        ids, am = dev[i:i + args.batch]["input_ids"], dev[i:i + args.batch]["attention_mask"]
        hs = hidden(ids, am)
        r = real_mask(am).to(dev_device)
        for l in LAYERS:
            x = F.normalize(hs[l].float() - center[l], dim=-1).to(torch.bfloat16)
            sim = torch.einsum("bth,kh->btk", x, G[l]).float().clamp_min(0).masked_fill(~r[..., None], 0)
            M[l][i:i + len(ids)] = sim.amax(1).cpu().numpy().astype(np.float16)
            del sim, x
        a = torch.softmax(torch.einsum("bth,lh->btl", hs[-1].float(), Q), dim=1)            # (B, T, L), as Stage 5
        ent = -(a * torch.log(a.clamp_min(1e-30))).sum(1)                                   # (B, L)
        pad = (a * (am.to(dev_device) == 0)[..., None]).sum(1)
        mx = a.amax(1)
        for bi, b in enumerate(BANDS):
            cols = band_t == bi
            att[b]["entropy"] += float(ent[:, cols].sum())
            att[b]["eff_positions"] += float(ent[:, cols].exp().sum())
            att[b]["max_weight"] += float(mx[:, cols].sum())
            att[b]["pad_mass"] += float(pad[:, cols].sum())
            att[b]["count"] += int(cols.sum()) * len(ids)
        del hs, a, ent, pad, mx
for b in BANDS:
    c = att[b].pop("count")
    att[b] = {k: v / c for k, v in att[b].items()}
log("dev chunks done")

# ---- the rule on the stored Stage 5 logits, by group -------------------------------------------------
full = pd.read_csv(csv_path)
dv = full[full.split == "dev"].reset_index(drop=True)
sets_tr = [frozenset(c for c in x.split(";") if c) for x in full[full.split == "train"]["labels"].astype(str)]
sets_dv = [frozenset(c for c in x.split(";") if c) for x in dv["labels"].astype(str)]
freq = Counter(c for s_ in sets_tr for c in s_)
seen = set(freq)
devcodes = set().union(*sets_dv)
col = {c: j for j, c in enumerate(classes)}
GROUPS = {"never seen": devcodes - seen, "seen 1-7": {c for c in seen if freq[c] <= 7}, "seen 8+": {c for c in seen if freq[c] >= 8},
          "all": seen | (devcodes - seen), "seen once": {c for c in seen if freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= freq[c] <= 7}}
GC = {g: np.array(sorted(col[c] for c in v if c in col)) for g, v in GROUPS.items()}
note_of = {s_: i for i, s_ in enumerate(sets_dv)}
_, grp = np.unique(dev_notes, return_inverse=True)
first = np.array([np.argmax(grp == g) for g in range(grp.max() + 1)])
idx = np.array([note_of[frozenset(classes[j] for j in np.flatnonzero(dev_labels[i]))] for i in first])[grp]
Y = np.zeros((len(sets_dv), L), np.uint8)
Y[idx] = dev_labels


def rp_all(chunk_scores):
    Sn = np.full((len(sets_dv), L), -np.inf, np.float32)
    np.maximum.at(Sn, idx, chunk_scores)
    out = {}
    for g, cols in GC.items():
        s_, y = Sn[:, cols], Y[:, cols]
        R = y.sum(1)
        cum = np.cumsum(np.take_along_axis(y, np.argsort(-s_, axis=1, kind="stable"), 1), 1)
        ok = R > 0
        out[g] = 100 * float(np.mean(cum[ok, R[ok] - 1] / R[ok]))
    return out


mu, sd = st_lg.mean(1, keepdims=True), st_lg.std(1, keepdims=True)
rule = lambda E: mu + lam * (st_lg - mu) + 1.0 * sd * E
res = {"stage4": args.stage4, "stage5_preds": args.stage5_preds, "layers": LAYERS, "powers": POWERS, "keys": K,
       "description_texts": len(texts), "attention_by_band": att, "rule": {}}
res["rule"]["PLANT alone"] = rp_all(st_lg)
res["rule"]["exact"] = rp_all(rule((ssp.csr_matrix(P) @ S).toarray()))
for l in LAYERS:
    Ml = M[l].astype(np.float32)
    res.setdefault("match_stats", {})[str(l)] = {"mean_M": float(Ml.mean()), "mean_M_where_present": float(Ml[P > 0].mean()),
                                                 "mean_M_where_absent": float(Ml[P == 0].mean())}
    for p in POWERS:
        m = np.maximum(P, Ml ** p)
        res["rule"][f"ctx layer {l} p {p:g}"] = rp_all(rule((ssp.csr_matrix(m) @ S).toarray()))
json.dump(res, open(args.out, "w"), indent=1)
print(f"\ndev, note-level R-precision x 100 ({os.path.basename(os.path.normpath(args.stage5_preds))})")
print(f"{'':28s}" + "".join(f"{g:>12s}" for g in GROUPS))
for name, r_ in res["rule"].items():
    print(f"{name:28s}" + "".join(f"{r_[g]:12.1f}" for g in GROUPS))
print("\nplanted attention at Stage 5 start, by band:", json.dumps(att, indent=1))
print("match stats:", json.dumps(res["match_stats"], indent=1))
log("PROBE_DONE")
