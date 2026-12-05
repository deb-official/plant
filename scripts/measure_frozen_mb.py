"""Wave-1 measurements M1-M3 (docs/design-paths/frozen-planting.md) on the frozen-LLM Stage 4 output (dev only, no training).

The frozen planting leaves the LoRA at B = 0, so Stage 5 starts from the base model's hidden states: this loads the
4-bit Qwen3-8B exactly as diag_attn.py does (no LoRA needed), the planted queries from Stage 4's pytorch_model.bin, and
the first chunk of N dev documents built as multilabel_classify.chunk_text builds it.
  M1  sigma: std over real non-special tokens of s_lt = h_t . q_l (fp32), per (chunk, label); median overall, by band
  M2  attention at tau in {1, sigma/3, sigma, 3 sigma} over real non-special tokens, and as run (softmax over all 512
      positions, unscaled): effective tokens 1/sum a^2, mass on position 0, on the last real token, on padding (as run);
      by band, gold pairs and all pairs
  M3  code spread: ||q_mean|| / mean ||q_l||; participation ratio of Q's singular values (raw, centred); mean |cos|
      between labels (overall, within 1-7); reference: the as-run baseline's random codes [W_k,h^T W_q,h e_l]_h
Usage: python measure_frozen_mb.py --s4 S4DIR --part labels_partition.json --csv CSV --base_ckpt S2_pytorch_model.bin --out OUT.json
"""
import argparse, json, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--s4", required=True); ap.add_argument("--part", required=True); ap.add_argument("--csv", required=True)
ap.add_argument("--base_ckpt", default=None); ap.add_argument("--n", type=int, default=256); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--out", required=True); ap.add_argument("--model", default="Qwen/Qwen3-8B")
args = ap.parse_args()
t0 = time.time(); dev = torch.device("cuda"); torch.manual_seed(0)
log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

part = json.load(open(args.part)); classes = part["classes"]; L = len(classes); col = {c: j for j, c in enumerate(classes)}
band = np.full(L, -1)
for name, b in (("zero", 0), ("rare", 1), ("not_rare", 2)):
    for c in part[name]:
        band[col[c]] = b
assert (band >= 0).all()
BANDS = {0: "never", 1: "1-7", 2: "8+"}

tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
df = pd.read_csv(args.csv); dv = df[df.split == "dev"].reset_index(drop=True).iloc[: args.n]
cls_id = tok.cls_token_id or tok.bos_token_id or tok.pad_token_id
sep_id = tok.sep_token_id or tok.eos_token_id or tok.pad_token_id
ids = torch.zeros(len(dv), 512, dtype=torch.long); msk = torch.zeros(len(dv), 512, dtype=torch.long)
Y = np.zeros((len(dv), L), np.uint8)
for i, (text, labs) in enumerate(zip(dv["text"].astype(str), dv["labels"].fillna("").astype(str))):
    t = tok(text, add_special_tokens=False)["input_ids"][:510]
    row = [cls_id] + t + [sep_id]
    ids[i, : len(row)] = torch.tensor(row); msk[i, : len(row)] = 1
    for c in labs.split(";"):
        if c in col:
            Y[i, col[c]] = 1
log(f"{len(dv)} dev docs, cls {cls_id}, sep {sep_id}, gold pairs {int(Y.sum())}, padded first chunks {(msk.sum(1) < 512).float().mean():.1%}")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
sd4 = torch.load(f"{args.s4}/pytorch_model.bin", map_location="cpu", mmap=True, weights_only=False)
lb = [k for k in sd4 if "lora_B" in k]
log(f"Stage 4: {len(lb)} lora_B tensors, max |B| = {max(float(sd4[k].abs().max()) for k in lb) if lb else 'none'} (must be 0 for frozen planting)")
Q = torch.nan_to_num(sd4["label_embeddings.weight"].float()).to(dev); del sd4
log("queries", tuple(Q.shape))

# ---------------- M3 (no data needed)
def spread(M):
    M = M.float(); n = M.norm(dim=1)
    mean = M.mean(0)
    sv = torch.linalg.svdvals(M); svc = torch.linalg.svdvals(M - mean)
    pr = lambda s: float((s.pow(2).sum()) ** 2 / s.pow(4).sum())
    U = M / n.clamp_min(1e-12)[:, None]
    idx = torch.randperm(M.shape[0], device=M.device)[:3000]
    C = (U[idx] @ U[idx].T).abs(); C.fill_diagonal_(float("nan"))
    r = {"mean_norm_ratio": float(mean.norm() / n.mean()), "pr_raw": pr(sv), "pr_centred": pr(svc), "mean_abs_cos": float(np.nanmean(C.cpu().numpy()))}
    b17 = torch.tensor(band == 1, device=M.device)
    U17 = U[b17][:3000]; C17 = (U17 @ U17.T).abs(); C17.fill_diagonal_(float("nan"))
    r["mean_abs_cos_1-7"] = float(np.nanmean(C17.cpu().numpy()))
    return r
m3 = {"planted": spread(Q)}
if args.base_ckpt:
    sb = torch.load(args.base_ckpt, map_location="cpu", mmap=True, weights_only=False)
    keys = [k for k in sb if "label_embeddings" in k or "in_proj" in k]
    log("baseline keys:", keys[:6])
    E = sb[[k for k in sb if k.endswith("label_embeddings.weight")][0]].float().to(dev)
    W = sb[[k for k in sb if k.endswith("in_proj_weight")][0]].float().to(dev)
    d = W.shape[1]; Wq, Wk = W[:d], W[d:2 * d]; Hh = 8; dh = d // Hh
    codes = torch.cat([(E @ Wq[h * dh:(h + 1) * dh].T) @ Wk[h * dh:(h + 1) * dh] for h in range(Hh)], dim=1) / dh ** 0.5
    m3["baseline_random_codes"] = spread(codes); del sb, E, W, codes
log("M3", json.dumps(m3))

# ---------------- M1, M2
acc = {}
def add(key, v, yb):
    v = v.float().cpu().numpy()
    d = acc.setdefault(key, {"gold": {0: [], 1: [], 2: []}, "all": {0: [], 1: [], 2: []}})
    for b in (0, 1, 2):
        m = band == b
        d["all"][b].append(v[:, m].ravel()[:: max(1, v[:, m].size // 5000)])
        d["gold"][b].append(v[:, m][yb[:, m] == 1])
def summ(key):
    out = {}
    for which in ("all", "gold"):
        for b in (0, 1, 2):
            x = np.concatenate(acc[key][which][b]) if acc[key][which][b] else np.array([])
            x = x[np.isfinite(x)]
            if x.size:
                out[f"{which}:{BANDS[b]}"] = {"median": float(np.median(x)), "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)), "n": int(x.size)}
    allx = np.concatenate([np.concatenate(acc[key]["all"][b]) for b in (0, 1, 2) if acc[key]["all"][b]])
    out["all:overall_median"] = float(np.median(allx[np.isfinite(allx)]))
    return out

batches = [list(range(i, min(i + args.bs, len(dv)))) for i in range(0, len(dv), args.bs)]
S_all = []
with torch.no_grad():
    for bi in batches:
        out = model(input_ids=ids[bi].to(dev), attention_mask=msk[bi].to(dev), output_hidden_states=True)
        h = out.hidden_states[-1].float()                                    # (b, 512, 4096) post final norm
        s = torch.einsum("btd,nd->bnt", h, Q)                                # (b, n, 512) fp32
        am = msk[bi].to(dev).bool(); B = am.shape[0]
        keep = am.clone(); keep[:, 0] = False; keep[torch.arange(B), am.sum(1) - 1] = False
        keep[:, 0] = keep[:, 0] | ~keep.any(1)
        k3 = keep[:, None, :].expand_as(s)
        sm = s.masked_fill(~k3, float("nan"))
        mu = torch.nanmean(sm, dim=-1, keepdim=True)
        sd = torch.sqrt(torch.nanmean((sm - mu) ** 2, dim=-1))              # (b, n)
        add("M1_sigma", sd, Y[bi]); S_all.append(None)
        del out, h
        torch.cuda.empty_cache()
        # as run: all 512 positions, unscaled
        a = torch.softmax(s, dim=-1)
        last = am.sum(1) - 1
        add("M2_asrun|eff_tokens", 1.0 / (a * a).sum(-1), Y[bi])
        add("M2_asrun|pos0_mass", a[..., 0], Y[bi])
        add("M2_asrun|last_mass", a.gather(-1, last[:, None, None].expand(-1, a.shape[1], 1)).squeeze(-1), Y[bi])
        add("M2_asrun|pad_mass", (a * (~am)[:, None, :].float()).sum(-1), Y[bi])
        acc.setdefault("_s_batches", []).append((s.cpu(), keep.cpu(), bi))
        del a
sigma = round(summ("M1_sigma")["all:overall_median"] * 2) / 2
log("sigma (median std over tokens, rounded to 0.5):", sigma)
m2 = {}
for name, tau in (("1", 1.0), ("sigma/3", sigma / 3), ("sigma", sigma), ("3sigma", 3 * sigma)):
    for s, keep, bi in acc["_s_batches"]:
        s = s.to(dev); keep = keep.to(dev)
        a = torch.softmax((s / tau).masked_fill(~keep[:, None, :], float("-inf")), dim=-1)
        add(f"M2_tau={name}|eff_tokens", 1.0 / (a * a).sum(-1), Y[bi])
        add(f"M2_tau={name}|max_w", a.max(-1).values, Y[bi])
acc.pop("_s_batches")
res = {"sigma": sigma, "M1": summ("M1_sigma"), "M2": {k: summ(k) for k in acc if k.startswith("M2")}, "M3": m3,
       "n_docs": len(dv), "s4": args.s4}
json.dump(res, open(args.out, "w"), indent=1)
log("wrote", args.out)
print(json.dumps({"sigma": sigma, "M1_by_band": {k: v["median"] for k, v in res["M1"].items() if k.startswith("all:") and isinstance(v, dict)},
                  "asrun_pos0_gold": {k: v["median"] for k, v in res["M2"]["M2_asrun|pos0_mass"].items() if k.startswith("gold") and isinstance(v, dict)},
                  "asrun_eff_gold": {k: v["median"] for k, v in res["M2"]["M2_asrun|eff_tokens"].items() if k.startswith("gold") and isinstance(v, dict)},
                  "M3": m3}, indent=1))
