"""M1 sigma of a Stage 4 output, as Stage 5 will see it (docs/design-paths/frozen-planting.md: W1-D's temperature for a new
planting is tau = 3 sigma). Dataset-generic (EURLEX57K with Qwen3-8B, CodiEsp with Mistral-7B, ...); dev only, no
training, nothing written but --out (and --qscale_out).

  sigma = median over (chunk, label) pairs of the population std, over the chunk's real non-special tokens, of
          s_lt = h_t . q_l in float32, rounded to 0.5 (round(2 x) / 2, as measured on 2026-11-29).
          h_t: last hidden state of the Stage 4 trunk; q_l: the planted label queries; every label, every chunk.

Loaded as Stage 5 loads it: multilabel_classify.load_base_model_and_tokenizer(S4DIR, model_name=MODEL), i.e.
LTRModel.from_pretrained: the base model in 4 bits (nf4, double quantisation, bf16 compute, as in training) with a fresh
LoRA into which Stage 4's LoRA weights are loaded (pytorch_model.bin), and the planted queries (bf16, as Stage 5 holds
them); Stage 5's tokenizer. Chunks: the first chunk of each of the first N dev documents of the CSV (split dev or val, in
file order; all of them if there are fewer, as on CodiEsp's 250), built by multilabel_classify.chunk_text (first token,
up to 510 text tokens, last token, right padding to 512). Tokens kept: the real tokens without position 0 and the last real token (PLANT_HEAD nospec's softmax set; a chunk
with no such token keeps position 0). The trunk runs in eval mode under bf16 autocast, as in Stage 5's Trainer
(--autocast 0: without); the scores in float32 with autocast off, as the nospec path computes them.

LoRA check (raises on failure): every LoRA tensor of pytorch_model.bin is in the loaded model with the same value (cast to
the model's dtype), every LoRA tensor of the model is in the file, and the planted queries equal the file's (cast); on
the first dev chunk the hidden states with the adapter differ from those with the adapter disabled if and only if some
lora_B is non-zero. --expect_lora nonzero (a planting that trained the LoRA) or zero (frozen planting) also requires that.

--qscale_out PATH (A1, docs/design-paths/heads.md; needs --part): the same pass also saves
(torch.save) {"classes": the partition's classes (the query rows' order), "sigma_l": per label, the median over the chunks
of the same per-(chunk, label) std (nanmedian, float64), "sigma_bar": the overall median over every finite (chunk, label)
pair, unrounded (= sigma_median of --out), "seen": train freq > 0 (not in the partition's "zero" list), "qspread": q75/q25
of sigma_l over the seen labels} for Stage 5's PLANT_HEAD=qnorm (PLANT_QSCALE), adds a summary to --out, and prints
"RD_QSPREAD <q75/q25>" before the last line. It raises if a sigma_l is not finite or not > 0 (qnorm refuses such a file).

Usage:
  python rd_measure_sigma.py --s4 S4DIR --model MODEL --csv CSV [--part labels_partition.json] [--n 256] [--bs 8]
                             [--expect_lora any|nonzero|zero] [--autocast 1|0] --out OUT.json [--qscale_out QSCALE.pt]
      (run from the scripts directory: it imports multilabel_classify; last line printed: "RD_SIGMA <sigma>")
  python rd_measure_sigma.py --ph_from_json OUT.json --mult M
      prints "<sigma> <tau> <PH>", tau = M x sigma, PH = "nospec,temp=<tau>" (rd_tau_sigma.sh, TAU_SIGMA_MULT)
  python rd_measure_sigma.py --qspread_from_qscale QSCALE.pt
      prints "<qspread> <train|skip>": q75/q25 of the file's sigma_l over its seen labels, recomputed (and checked against
      the stored value); train if >= QSPREAD_MIN = 1.5, the A1 gate (rd_tau_sigma.sh, rd_arm.sbatch QNORM=1)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

N_DEFAULT = 256
# A1's gate (docs/design-paths/frozen-planting.md): train only if q75/q25 of sigma_l over the seen labels is
# at least this; below it A1 is a near no-op and the job stops before training.
QSPREAD_MIN = 1.5
# PLANT_* switches that do not change how Stage 5 loads a Stage 4 output; removed before multilabel_classify is imported,
# which parses (and validates) them at import time.
_HEAD_SWITCHES = ("PLANT_HEAD", "PLANT_BASE_HEAD", "PLANT_OPT", "PLANT_FIX", "PLANT_SCORER", "PLANT_PLANTED",
                  "PLANT_LORA_TRAIN", "PLANT_QSCALE")


# ------------------------------------------------------------------------------------------------ sigma -> tau -> PH
def round_half(x):
    """Round to the nearest multiple of 0.5 (Python's round: halves to even), as on 2026-11-29."""
    return round(float(x) * 2) / 2


def tau_for(sigma, mult):
    """tau = mult x sigma; both must be finite and > 0."""
    sigma, mult = float(sigma), float(mult)
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be finite and > 0, got {sigma!r}")
    if not (math.isfinite(mult) and mult > 0):
        raise ValueError(f"TAU_SIGMA_MULT must be finite and > 0, got {mult!r}")
    return round(mult * sigma, 6)


def fmt(x):
    """4.5 -> '4.5', 6.0 -> '6' (multilabel_classify parses temp=X with float)."""
    return format(float(x), "g")


def ph_for(sigma, mult):
    """PLANT_HEAD of W1-D at tau = mult x sigma: 'nospec,temp=<tau>'."""
    return f"nospec,temp={fmt(tau_for(sigma, mult))}"


# ------------------------------------------------------------------------------------------------ the measurement
def nospec_keep(attention_mask):
    """(b, T) bool: the tokens of PLANT_HEAD nospec's softmax (multilabel_classify MultilabelICDPlantClassifier): real
    tokens without position 0 and the last real token; a chunk with no such token keeps position 0."""
    import torch
    am = attention_mask.bool()
    keep = am.clone()
    keep[:, 0] = False
    keep[torch.arange(am.size(0), device=am.device), am.long().sum(1) - 1] = False
    keep[:, 0] = keep[:, 0] | ~keep.any(1)
    return keep


def chunk_stds(hidden_states, queries, attention_mask):
    """(b, n) float32: per (chunk, label), the population std over nospec_keep's tokens of h_t . q_l, computed as the
    nospec path computes the scores (float32, autocast off). Positions outside the set never enter, whatever they hold."""
    import torch
    keep = nospec_keep(attention_mask)[:, None, :]                                             # (b, 1, T)
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        s = torch.einsum("btd,nd->bnt", hidden_states.float(), queries.float())                 # (b, n, T)
        cnt = keep.sum(-1).to(torch.float32)                                                    # (b, 1)
        mu = s.masked_fill(~keep, 0.0).sum(-1) / cnt                                            # (b, n)
        dev = (s - mu[..., None]).masked_fill(~keep, 0.0)
        return (dev.pow(2).sum(-1) / cnt).sqrt()


def summarise(stds, band=None, legacy_bs=8):
    """stds: (N, L) numpy float. sigma = round_half(median over all finite (chunk, label) values). With band (L,) in
    {0 never seen, 1 seen 1-7, 2 seen 8+}: medians by band, and the 2026-11-29 script's band-stratified subsample median
    (per batch of legacy_bs chunks and band, every max(1, size // 5000)-th value) for comparison."""
    import numpy as np
    x = np.asarray(stds, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        raise ValueError("no finite std: cannot measure sigma")
    med = float(np.median(x[fin]))
    out = {"sigma": round_half(med), "sigma_median": med, "pairs": int(x.size), "nonfinite_pairs": int((~fin).sum()),
           "q25": float(np.percentile(x[fin], 25)), "q75": float(np.percentile(x[fin], 75))}
    if band is not None:
        band = np.asarray(band)
        names = {0: "never", 1: "1-7", 2: "8+"}
        out["by_band"] = {}
        for b_, nm in names.items():
            v = x[:, band == b_]
            v = v[np.isfinite(v)]
            if v.size:
                out["by_band"][nm] = {"median": float(np.median(v)), "pairs": int(v.size)}
        parts = []
        for i in range(0, x.shape[0], legacy_bs):
            for b_ in names:
                v = x[i:i + legacy_bs][:, band == b_]
                parts.append(v.ravel()[:: max(1, v.size // 5000)])
        leg = np.concatenate(parts) if parts else np.array([])
        leg = leg[np.isfinite(leg)]
        out["legacy_subsample_median"] = float(np.median(leg)) if leg.size else None
    return out


def first_dev_chunks(csv, tokenizer, n, chunk_text, max_length=512):
    """The first chunk (multilabel_classify.chunk_text) of each of the first n dev documents (CSV column split = dev or
    val, in file order; text read as multilabel_classify.get_data reads it); every dev document if there are fewer
    (CodiEsp has 250). Returns (input_ids (m, T), attention_mask (m, T), row numbers, dev documents without a chunk
    skipped), m = min(n, dev documents with a chunk)."""
    import numpy as np
    import pandas as pd
    import torch
    head = pd.read_csv(csv, nrows=0).columns
    if "split" not in head:
        raise ValueError(f"{csv}: no split column, so no dev split")
    df = pd.read_csv(csv, usecols=["text", "split"], dtype={"text": str, "split": str})
    dv = df[df["split"].isin(["dev", "val"])]
    if dv.empty:
        raise ValueError(f"{csv}: no dev/val rows")
    ids, msk, rows, skipped = [], [], [], 0
    for row, text in zip(dv.index, dv["text"].astype(str)):
        ch = chunk_text(text, True, np.zeros(1, dtype=np.uint8), tokenizer, max_length, overlap=10)
        if not ch:
            skipped += 1
            continue
        ids.append(ch[0]["input_ids"]); msk.append(ch[0]["attention_mask"]); rows.append(int(row))
        if len(ids) == n:
            break
    if not ids:
        raise ValueError(f"{csv}: no dev document with a chunk")
    if len(ids) < n:
        print(f"[sigma] {csv}: {len(ids)} dev documents with a chunk, {n} requested: all of them are used", flush=True)
    return torch.stack(ids).long(), torch.stack(msk).long(), rows, skipped


def measure(model, input_ids, attention_mask, bs=8, autocast=True):
    """(N, L) float32 CPU tensor of chunk_stds over batches of bs chunks; model = Stage 5's LTRModel (its forward returns
    hidden_states; the planted queries are model.label_embeddings.weight)."""
    import torch
    if getattr(model, "label_up_proj", None) is not None:
        raise NotImplementedError("factorised label queries (label_embed_rank) are not supported")
    Q = model.label_embeddings.weight
    dev = Q.device
    out = []
    with torch.no_grad():
        for i in range(0, input_ids.size(0), bs):
            ii, aa = input_ids[i:i + bs].to(dev), attention_mask[i:i + bs].to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast and dev.type == "cuda"):
                h = model(input_ids=ii, attention_mask=aa)["hidden_states"]
            out.append(chunk_stds(h, Q, aa).cpu())
    return torch.cat(out)


# ------------------------------------------------------------------------------------------------ the LoRA check
def lora_report(model, file_sd):
    """Compare the model's LoRA tensors and planted queries with the Stage 4 state dict they were loaded from."""
    import torch
    msd = model.state_dict()
    is_lora = lambda k: ".lora_A." in k or ".lora_B." in k
    f_l = sorted(k for k in file_sd if is_lora(k))
    m_l = sorted(k for k in msd if is_lora(k))
    not_in_model = sorted(set(f_l) - set(m_l))
    not_in_file = sorted(set(m_l) - set(f_l))
    differ = [k for k in f_l if k in msd and not torch.equal(msd[k].detach().cpu(), file_sd[k].to(msd[k].dtype).cpu())]
    b_keys = [k for k in f_l if ".lora_B." in k]
    q_key = "label_embeddings.weight"
    q_ok = (q_key in file_sd and q_key in msd
            and torch.equal(msd[q_key].detach().cpu(), file_sd[q_key].to(msd[q_key].dtype).cpu()))
    return {"file_lora_tensors": len(f_l), "model_lora_tensors": len(m_l), "not_in_model": not_in_model[:5],
            "n_not_in_model": len(not_in_model), "not_in_file": not_in_file[:5], "n_not_in_file": len(not_in_file),
            "differ": differ[:5], "n_differ": len(differ),
            "file_lora_B_max": max((float(file_sd[k].float().abs().max()) for k in b_keys), default=0.0),
            "model_lora_dtypes": sorted({str(msd[k].dtype) for k in m_l}),
            "file_lora_dtypes": sorted({str(file_sd[k].dtype) for k in f_l}),
            "queries_equal": bool(q_ok),
            "queries_dtype": str(msd[q_key].dtype) if q_key in msd else None}


def adapter_delta(model, input_ids, attention_mask, autocast=True):
    """Max |h_with_adapter - h_adapter_disabled| over the real tokens of one batch (and the relative norm)."""
    import torch
    dev = model.label_embeddings.weight.device
    ii, aa = input_ids.to(dev), attention_mask.to(dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast and dev.type == "cuda"):
        h_on = model(input_ids=ii, attention_mask=aa)["hidden_states"].float()
        with model.ground_model.disable_adapter():
            h_off = model(input_ids=ii, attention_mask=aa)["hidden_states"].float()
    real = aa.bool()
    d = (h_on - h_off)[real]
    return {"max_abs": float(d.abs().max()), "rel_norm": float(d.norm() / h_off[real].norm().clamp_min(1e-30)),
            "real_tokens": int(real.sum())}


def check_lora(report, delta, expect="any"):
    """Raise ValueError unless the Stage 4 LoRA is in the model as stored (and has an effect iff a lora_B is non-zero)."""
    problems = []
    if report["file_lora_tensors"] == 0:
        problems.append("no LoRA tensor in the Stage 4 file")
    if report["n_not_in_model"] or report["n_not_in_file"]:
        problems.append(f"LoRA keys differ: {report['n_not_in_model']} of the file not in the model (e.g. "
                        f"{report['not_in_model']}), {report['n_not_in_file']} of the model not in the file (e.g. "
                        f"{report['not_in_file']})")
    if report["n_differ"]:
        problems.append(f"{report['n_differ']} LoRA tensors differ from the file (e.g. {report['differ']})")
    if not report["queries_equal"]:
        problems.append("the planted queries differ from the file's")
    nonzero_b = report["file_lora_B_max"] > 0
    if nonzero_b and not delta["max_abs"] > 0:
        problems.append(f"lora_B is non-zero (max {report['file_lora_B_max']:.3g}) but the hidden states do not change "
                        f"with the adapter: the LoRA is not applied")
    if not nonzero_b and delta["max_abs"] != 0:
        problems.append(f"every lora_B is 0 but the hidden states change with the adapter (max {delta['max_abs']:.3g})")
    if expect == "nonzero" and not nonzero_b:
        problems.append("--expect_lora nonzero: every lora_B is 0 (a planting with the LLM frozen?)")
    if expect == "zero" and nonzero_b:
        problems.append(f"--expect_lora zero: lora_B is non-zero (max {report['file_lora_B_max']:.3g})")
    if problems:
        raise ValueError("LoRA check failed: " + "; ".join(problems))
    return "applied (lora_B non-zero, hidden states change)" if nonzero_b else "zero (lora_B = 0, hidden states unchanged)"


def s4_weights(s4):
    """The file LTRModel.from_pretrained loads: model.safetensors if present, else pytorch_model.bin."""
    import torch
    st = os.path.join(s4, "model.safetensors")
    if os.path.exists(st):
        from safetensors.torch import load_file
        return st, load_file(st)
    pt = os.path.join(s4, "pytorch_model.bin")
    return pt, torch.load(pt, map_location="cpu", mmap=True, weights_only=False)


def label_bands(part_path, n_labels):
    """(L,) band per query row from labels_partition.json (rows in its classes order, as Stage 4's df_lbs), or None."""
    import numpy as np
    part = json.load(open(part_path))
    classes = part["classes"]
    if len(classes) != n_labels:
        print(f"[sigma] {part_path}: {len(classes)} classes != {n_labels} query rows; no bands", flush=True)
        return None
    col = {c: j for j, c in enumerate(classes)}
    band = np.full(n_labels, -1)
    for name, b_ in (("zero", 0), ("rare", 1), ("not_rare", 2)):
        for c in part.get(name, {}):
            if c in col:
                band[col[c]] = b_
    return band


# ------------------------------------------------------------------------------------------------ A1: per-label scales
def part_classes_seen(part_path, n_labels):
    """--qscale_out: (classes, seen) from labels_partition.json. classes in its order (the query rows' order, as Stage 4's
    df_lbs); seen = not in its "zero" list (train freq > 0). Raises if the lengths differ or there is no "zero" list."""
    import numpy as np
    part = json.load(open(part_path))
    classes = [str(c) for c in part["classes"]]
    if len(classes) != n_labels:
        raise ValueError(f"--qscale_out: {part_path} has {len(classes)} classes, the planting {n_labels} query rows")
    if "zero" not in part:
        raise ValueError(f"--qscale_out: {part_path} has no 'zero' list, so the never-seen labels are unknown")
    zero = {str(c) for c in part["zero"]}
    return classes, np.array([c not in zero for c in classes], dtype=bool)


def qspread(sigma_l, seen):
    """q75 / q25 (numpy's linear percentiles) of sigma_l over the seen labels."""
    import numpy as np
    s = np.asarray(sigma_l, dtype=np.float64)[np.asarray(seen, dtype=bool)]
    if s.size == 0:
        raise ValueError("qspread: no seen label")
    return float(np.percentile(s, 75) / np.percentile(s, 25))


def qscale_from_stds(stds, classes, seen):
    """A1 from M1's (N, L) matrix of chunk_stds: sigma_l = the per-label median over the chunks
    (nanmedian, float64), sigma_bar = the median over every finite (chunk, label) pair, unrounded (summarise's
    sigma_median), seen as given, qspread = q75/q25 of sigma_l over the seen labels. Raises if a sigma_l is not finite or
    not > 0 (Stage 5's qnorm refuses such a file)."""
    import warnings
    import numpy as np
    x = np.asarray(stds, dtype=np.float64)
    seen = np.asarray(seen, dtype=bool)
    if x.ndim != 2 or x.shape[1] != len(classes) or seen.shape != (x.shape[1],):
        raise ValueError(f"qscale: stds {x.shape}, {len(classes)} classes, seen {seen.shape}")
    fin = np.isfinite(x)
    if not fin.any():
        raise ValueError("qscale: no finite std")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # an all-NaN column gives NaN, refused below
        sigma_l = np.nanmedian(x, axis=0)
    bad = ~(np.isfinite(sigma_l) & (sigma_l > 0))
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"--qscale_out: {int(bad.sum())} labels have a sigma_l that is not finite or not > 0 (the first: "
                         f"{classes[i]!r}, {float(sigma_l[i])!r}); Stage 5's qnorm would refuse the file")
    return {"classes": [str(c) for c in classes], "sigma_l": sigma_l, "sigma_bar": float(np.median(x[fin])), "seen": seen,
            "qspread": qspread(sigma_l, seen)}


def qscale_summary(qs):
    """JSON summary of qscale_from_stds's result (for --out and the log)."""
    import numpy as np
    sl, seen = qs["sigma_l"], qs["seen"]
    r = qs["sigma_bar"] / sl[seen]
    return {"qspread": qs["qspread"], "q25_seen": float(np.percentile(sl[seen], 25)),
            "q75_seen": float(np.percentile(sl[seen], 75)), "n_seen": int(seen.sum()), "n_never": int((~seen).sum()),
            "sigma_bar": qs["sigma_bar"], "f_at_0.5": int((r < 0.5).sum()), "f_at_2": int((r > 2).sum())}


def qgate(spread):
    """A1's gate: 'train' if spread >= QSPREAD_MIN, else 'skip'. Raises unless spread is finite and > 0."""
    spread = float(spread)
    if not (math.isfinite(spread) and spread > 0):
        raise ValueError(f"qspread must be finite and > 0, got {spread!r}")
    return "train" if spread >= QSPREAD_MIN else "skip"


def qgate_from_file(path):
    """(qspread, 'train' | 'skip') of a --qscale_out file: q75/q25 of its sigma_l over its seen labels, recomputed and
    checked against the stored value."""
    import torch
    if not os.path.isfile(path):
        raise ValueError(f"no qscale file {path}")
    Q = torch.load(path, map_location="cpu", weights_only=False)
    missing = {"classes", "sigma_l", "sigma_bar", "seen", "qspread"} - set(Q)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    s = qspread(torch.as_tensor(Q["sigma_l"]).double().numpy(), torch.as_tensor(Q["seen"]).bool().numpy())
    if s != float(Q["qspread"]):
        raise ValueError(f"{path}: stored qspread {Q['qspread']!r}, recomputed {s!r}")
    return s, qgate(s)


def main_measure(a):
    t0 = time.time()
    log = lambda *x: print(f"[sigma {time.time() - t0:6.0f}s]", *x, flush=True)
    removed = {k: os.environ.pop(k) for k in _HEAD_SWITCHES if k in os.environ}
    if removed:
        log("not used for loading, removed before importing multilabel_classify:", removed)
    sys.argv = [sys.argv[0]]
    import numpy as np
    import torch
    import multilabel_classify as mc
    import xcube.l2r.models.core as core
    log("torch", torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU",
        "| multilabel_classify", mc.__file__, "| xcube", os.path.dirname(core.__file__))
    model, tokenizer = mc.load_base_model_and_tokenizer(a.s4, model_name=a.model)
    if type(model).__name__ != "LTRModel":
        raise ValueError(f"{a.s4} loaded as {type(model).__name__}, not a Stage 4 LTRModel")
    model.eval()
    Q = model.label_embeddings.weight
    L = Q.shape[0]
    nonfinite_rows = int((~torch.isfinite(Q.float()).all(1)).sum())
    log(f"loaded: {L} planted queries ({Q.dtype}, {nonfinite_rows} non-finite rows), lookup_table "
        f"{'None' if model.lookup_table is None else 'present'}")
    wpath, file_sd = s4_weights(a.s4)
    rep = lora_report(model, file_sd)
    del file_sd
    ids, msk, rows, skipped = first_dev_chunks(a.csv, tokenizer, a.n, mc.chunk_text)
    real = msk.sum(1)
    log(f"{len(rows)} dev first chunks (rows {rows[0]}..{rows[-1]}, {skipped} skipped), real tokens median "
        f"{int(real.median())}, padded {float((real < msk.size(1)).float().mean()):.1%}")
    delta = adapter_delta(model, ids[:1], msk[:1], autocast=bool(a.autocast))
    verdict = check_lora(rep, delta, a.expect_lora)
    log("LoRA check:", verdict, json.dumps({**{k: rep[k] for k in ("file_lora_tensors", "file_lora_B_max",
                                                                  "model_lora_dtypes", "queries_dtype")}, **delta}))
    stds = measure(model, ids, msk, bs=a.bs, autocast=bool(a.autocast)).numpy()
    band = label_bands(a.part, L) if a.part else None
    res = summarise(stds, band, legacy_bs=a.bs)
    res.update({"tau_3sigma": tau_for(res["sigma"], 3) if res["sigma"] > 0 else None, "s4": os.path.abspath(a.s4),
                "weights": wpath, "model": a.model, "csv": os.path.abspath(a.csv), "part": a.part, "n_requested": a.n,
                "n_chunks": len(rows),
                "n_labels": int(L), "dev_rows": [rows[0], rows[-1]], "skipped_dev_docs": skipped,
                "real_tokens_median": int(real.median()), "padded_chunks": float((real < msk.size(1)).float().mean()),
                "nonfinite_query_rows": nonfinite_rows, "autocast": bool(a.autocast), "lora": {**rep, "delta": delta,
                "verdict": verdict}, "script_md5": hashlib.md5(open(__file__, "rb").read()).hexdigest(),
                "multilabel_classify": mc.__file__, "xcube": os.path.dirname(core.__file__),
                "seconds": round(time.time() - t0, 1)})
    if not res["sigma"] > 0:
        raise ValueError(f"sigma rounds to {res['sigma']} (median {res['sigma_median']:.4g}): no temperature from it")
    qs = None
    if a.qscale_out:   # A1: per-label scales from the same (chunk, label) matrix, no second pass
        classes, seen = part_classes_seen(a.part, L)
        qs = qscale_from_stds(stds, classes, seen)
        if qs["sigma_bar"] != res["sigma_median"]:
            raise ValueError(f"qscale: sigma_bar {qs['sigma_bar']!r} != sigma_median {res['sigma_median']!r}")
        torch.save({"classes": qs["classes"], "sigma_l": torch.from_numpy(qs["sigma_l"]), "sigma_bar": qs["sigma_bar"],
                    "seen": torch.from_numpy(qs["seen"]), "qspread": qs["qspread"], "s4": res["s4"],
                    "part": os.path.abspath(a.part), "n_chunks": len(rows), "script_md5": res["script_md5"]}, a.qscale_out)
        res["qscale"] = {"path": os.path.abspath(a.qscale_out), **qscale_summary(qs)}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    log("by band:", json.dumps(res.get("by_band")), "| legacy subsample median:", res.get("legacy_subsample_median"))
    log(f"sigma median {res['sigma_median']:.4f} -> {res['sigma']} (q25 {res['q25']:.3f}, q75 {res['q75']:.3f}, "
        f"{res['pairs']} pairs, {res['nonfinite_pairs']} non-finite); wrote {a.out}")
    if qs is not None:
        q = res["qscale"]
        log(f"qscale: q75/q25 of sigma_l over {q['n_seen']} seen labels = {q['qspread']:.4f} (q25 {q['q25_seen']:.4f}, q75 "
            f"{q['q75_seen']:.4f}; gate {QSPREAD_MIN}: {qgate(q['qspread'])}); f clipped at 0.5 for {q['f_at_0.5']} and at 2 "
            f"for {q['f_at_2']} labels; {q['n_never']} never-seen labels at f = 1; wrote {a.qscale_out}")
        print(f"RD_QSPREAD {qs['qspread']!r}", flush=True)
    print(f"RD_SIGMA {fmt(res['sigma'])}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--s4"); ap.add_argument("--model"); ap.add_argument("--csv"); ap.add_argument("--part", default=None)
    ap.add_argument("--n", type=int, default=N_DEFAULT); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--expect_lora", choices=("any", "nonzero", "zero"), default="any")
    ap.add_argument("--autocast", type=int, choices=(0, 1), default=1)
    ap.add_argument("--out")
    ap.add_argument("--qscale_out", default=None)
    ap.add_argument("--ph_from_json", default=None); ap.add_argument("--mult", default=None)
    ap.add_argument("--qspread_from_qscale", default=None)
    a = ap.parse_args(argv)
    if a.ph_from_json:
        if a.mult is None:
            ap.error("--ph_from_json needs --mult")
        sigma = json.load(open(a.ph_from_json))["sigma"]
        print(f"{fmt(sigma)} {fmt(tau_for(sigma, a.mult))} {ph_for(sigma, a.mult)}")
        return
    if a.qspread_from_qscale:
        s, verdict = qgate_from_file(a.qspread_from_qscale)
        print(f"{s!r} {verdict}")
        return
    missing = [k for k in ("s4", "model", "csv", "out") if not getattr(a, k)]
    if missing:
        ap.error("missing " + ", ".join("--" + k for k in missing))
    if a.n < 1 or a.bs < 1:
        ap.error("--n and --bs must be >= 1")
    if a.qscale_out and not a.part:
        ap.error("--qscale_out needs --part (the classes and the never-seen labels)")
    main_measure(a)


if __name__ == "__main__":
    main()
