"""CPU test of R3 (docs/design-paths/r3.md): PLANT_FIX=padmask in Stage 4's single-head L2R loss, the sigma
measurement (rd_measure_sigma.py) and the tau = m sigma automation (rd_tau_sigma.sh, rd_arm.sbatch TAU_SIGMA_MULT).

    pytest tests/test_r3.py                 (or, without pytest, from the repository root: PYTHONPATH=. python tests/test_r3.py;
                                             the children must import this checkout's xcube/: padmask is in core.py)

T and the runner half of Q check cluster job scripts (rd_tau_sigma.sh, rd_arm.sbatch, rd_s4r3.sbatch,
rd_cod_r3.sbatch) that are not part of the public release; without them test_r3_runners is skipped.

Each case runs in a fresh interpreter (learning2rank and multilabel_classify read the switches when imported). Checks:
  P0  PLANT_FIX unset, and idcg,notail without padmask: LTRModel's single-head logits, labels and loss are the code as
      run (bmm, lookup table, chunked_approxNDCG_loss), padding included; padding changes the loss and gets gradient
  P1  padmask (with idcg,notail and alone): padding logits -1e4 and grades 0, real positions unchanged; the loss =
      chunked_approxNDCG_loss on the masked tensors = a hand-written approxNDCG over the real tokens only; the loss is
      unchanged (exactly) when the hidden states at padding change, also under bf16 autocast; zero gradient reaches the
      hidden states at padding; candidate mode masks the same way
  P2  padmask leaves the planted-MHA path (PLANT_L2R_HEAD=mha) and Stage 5's view (lookup_table None) unchanged, and
      multilabel_classify (Stage 5) rejects the item; learning2rank parses it (L2R_PADMASK) and its chunker is unchanged
  S   rd_measure_sigma: the token set = nospec's (core.planted_keep); the per-(chunk, label) std = core.planted_head_stds =
      a hand loop, blind to non-finite values outside the set; median, rounding to 0.5, bands; tau and PH from sigma;
      first dev chunks as multilabel_classify.chunk_text builds them and the measurement on a fake LTRModel; the LoRA
      check on a tiny PEFT Mistral (B = 0, B != 0, not loaded, missing / extra keys, queries changed)
  T   rd_tau_sigma.sh from a fake measurement: PH, RD_SIGMA, RD_TAU exported and logged; bad inputs fail; bash -n on the
      runners
  Q   A1: rd_measure_sigma.py --qscale_out's sigma_l = a hand-computed per-label median of
      chunk_stds (on a matrix, and end to end on a fake Stage 4), sigma_bar = the unrounded overall median, seen from the
      partition's zero list, RD_QSPREAD = q75/q25 over the seen labels; the gate (train iff >= 1.5) in rd_tau_sigma.sh /
      rd_qnorm_gate and rd_arm.sbatch QNORM=1 (spread above, at and below 1.5; bad inputs fail; the runner's checks)
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.slow   # about 15 fresh interpreters: a minute or two on a laptop

# The directory the children run in, and where the shell runners would be: scripts/ (this test used to live there).
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
RUNNERS = ("rd_arm.sbatch", "rd_s4r3.sbatch", "rd_cod_r3.sbatch", "rd_tau_sigma.sh")

CHILD = r'''
import copy, json, math, os, sys, types
import torch, torch.nn as nn, torch.nn.functional as F
sys.argv = ["x"]
which = os.environ["WHICH"]; TMPD = os.environ["TMPD"]
out = {}
if which == "mc":   # Stage 5 must reject padmask (its PLANT_FIX parser raises at import)
    try:
        import multilabel_classify as mc
        out["raised"] = False
    except ValueError as e:
        out["raised"] = True; out["msg"] = str(e)
    print("JSON" + json.dumps(out)); sys.exit(0)
import xcube.l2r.models.core as core
from xcube.l2r.models.core import LTRConfig, LTRModel, chunked_approxNDCG_loss, masked_approxNDCG_loss, reshape_relevance_scores
from ptranking.ltr_adhoc.eval.eval_utils import LABEL_TYPE
if not hasattr(core, "l2r_mask_padding"):
    raise SystemExit(f"xcube from {core.__file__} has no padmask: run with PYTHONPATH=<the code root of this test>")
out["xcube"] = os.path.dirname(core.__file__)

B, T, D, L, H, V = 2, 12, 64, 6, 8, 1000
DH = D // H
torch.manual_seed(0)
ids = torch.randint(1, V, (B, T)); am = torch.ones(B, T, dtype=torch.long); am[1, 8:] = 0
ids[1, 8:] = 0                       # chunk_text pads with token id 0
real, pad = am.bool(), ~am.bool()
FIX = [s.strip() for s in os.environ.get("PLANT_FIX", "").split(",")]

class FakeLLM(nn.Module):
    """token id -> hidden state (own generator, the same map in every child); pad_noise > 0 changes the hidden states
    at padding only."""
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=D, model_type="qwen3", _name_or_path="fake")
        self.lin = nn.Linear(D, D)
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(D, D, generator=g) * 3 / D ** 0.5); self.lin.bias.copy_(torch.randn(D, generator=g))
        self.pad_noise = 0.0
    def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
        h = self.lin(F.one_hot(input_ids % D, D).float())
        if self.pad_noise and attention_mask is not None:
            g = torch.Generator().manual_seed(9)
            h = h + self.pad_noise * torch.randn(h.shape, generator=g) * (attention_mask == 0)[..., None]
        return types.SimpleNamespace(hidden_states=[h, h])

def approx_ndcg(s, g, ideal):   # hand-written: hat_i = 0.5 + sum_j sigmoid(10 (s_j - s_i)); linear gains
    hat = 0.5 + torch.sigmoid(10 * (s[None, :] - s[:, None])).sum(1)
    dcg = (g / torch.log2(1 + hat)).sum()
    gg = torch.sort(g, descending=True).values if ideal else g
    return dcg / (gg / torch.log2(torch.arange(g.numel()).float() + 2)).sum()

if which == "s4":   # Stage 4's single-head LTRModel under the PLANT_FIX of this child
    lookup = torch.randint(0, 11, (V, L), generator=torch.Generator().manual_seed(3)).float()
    lookup[0] = torch.tensor([5.0, 9.0, 1.0, 10.0, 3.0, 7.0])     # the padding token has grades (Qwen's "!" does)
    torch.manual_seed(1)
    m = LTRModel(LTRConfig(num_labels=L, hidden_size=D, label_chunk_size=4))   # 2 checkpointed label chunks (4 + 2)
    m.ground_model = FakeLLM(); m.lookup_table = lookup
    out["padmask_on"] = core.l2r_padmask_on()
    r = m(input_ids=ids, attention_mask=am)
    h = m.ground_model(ids, am).hidden_states[-1].detach()
    E = m.label_embeddings.weight.detach()
    lg = torch.bmm(h, E[None].expand(B, -1, -1).transpose(1, 2))
    gl = lookup[ids]
    lo, la = r["logits"].detach(), r["labels"]
    out["keys"] = sorted(r)
    out["logits_real_eq"] = bool(torch.equal(lo[real], lg[real])); out["labels_real_eq"] = bool(torch.equal(la[real], gl[real]))
    out["logits_pad_asrun"] = bool(torch.equal(lo[pad], lg[pad])); out["labels_pad_asrun"] = bool(torch.equal(la[pad], gl[pad]))
    out["logits_pad_m1e4"] = bool((lo[pad] == -1e4).all()); out["labels_pad_zero"] = bool((la[pad] == 0).all())
    out["pad_grades_asrun_sum"] = float(gl[pad].sum())
    out["loss"] = float(r["loss"])
    out["ref_asrun"] = float(chunked_approxNDCG_loss(lg, gl, label_chunk_size=4, label_type=LABEL_TYPE.Permutation, gpu=False))
    lgm, glm = lg.masked_fill(pad[:, :, None], -1e4), gl.masked_fill(pad[:, :, None], 0.0)
    out["ref_masked"] = float(chunked_approxNDCG_loss(lgm, glm, label_chunk_size=4, label_type=LABEL_TYPE.Permutation, gpu=False))
    vals = [approx_ndcg(lg[b][real[b], l], gl[b][real[b], l], "idcg" in FIX) for b in range(B) for l in range(L)]
    out["ref_trunc"] = float(-torch.stack(vals).mean())          # real tokens only, every (chunk, label) row
    m.ground_model.pad_noise = 100.0
    r2 = m(input_ids=ids, attention_mask=am)
    m.ground_model.pad_noise = 0.0
    out["pad_hidden_changed"] = float((r2["hidden_states"] - r["hidden_states"]).abs().max())
    out["pad_loss_diff"] = abs(float(r2["loss"]) - float(r["loss"]))
    out["pad_noise_real_logits_eq"] = bool(torch.equal(r2["logits"][real], r["logits"][real]))
    r3 = m(input_ids=ids, attention_mask=am)                       # gradient at the hidden states
    r3["hidden_states"].retain_grad(); r3["loss"].backward()
    gh = r3["hidden_states"].grad
    out["grad_pad_max"] = float(gh[pad].abs().max()); out["grad_real_max"] = float(gh[real].abs().max())
    out["emb_grad_ok"] = bool(torch.isfinite(m.label_embeddings.weight.grad).all() and m.label_embeddings.weight.grad.abs().sum() > 0)
    m.zero_grad()
    cand = torch.tensor([[0, 2, 4], [1, 3, 5]]); cm = torch.tensor([[True, True, False], [True, True, True]])
    rc = m(input_ids=ids, attention_mask=am, candidate_label_ids=cand, candidate_mask=cm)
    lc = torch.bmm(h, E[cand].transpose(1, 2)); gc = lookup[ids.unsqueeze(-1).expand(-1, -1, 3), cand.unsqueeze(1).expand(-1, T, -1)]
    if out["padmask_on"]:
        lc, gc = lc.masked_fill(pad[:, :, None], -1e4), gc.masked_fill(pad[:, :, None], 0.0)
    p_, t_ = reshape_relevance_scores(lc, gc)
    out["cand_loss"] = float(rc["loss"])
    out["cand_ref"] = float(masked_approxNDCG_loss(p_, t_, cm.reshape(-1), label_type=LABEL_TYPE.Permutation, gpu=False))
    out["cand_logits_eq"] = bool(torch.equal(rc["logits"].detach(), lc))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):   # bf16, as Stage 4's Trainer runs
        r5 = m(input_ids=ids, attention_mask=am)
        m.ground_model.pad_noise = 100.0
        r6 = m(input_ids=ids, attention_mask=am)
        m.ground_model.pad_noise = 0.0
    out["bf16_dtype"] = str(r5["logits"].dtype); out["bf16_pad_values"] = sorted({float(x) for x in r5["logits"][pad].float().unique()})[:3]
    out["bf16_loss_finite"] = bool(torch.isfinite(r5["loss"])); out["bf16_pad_loss_diff"] = abs(float(r6["loss"]) - float(r5["loss"]))
    m.lookup_table = None                                           # Stage 5's view of the same model
    with torch.no_grad():
        r7 = m(input_ids=ids, attention_mask=am)
    out["s5_keys"] = sorted(r7); out["s5_logits_eq"] = bool(torch.equal(r7["logits"], lg))
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "mha":   # the planted-MHA path (PLANT_L2R_HEAD=mha's model) under the PLANT_FIX of this child
    torch.manual_seed(1)
    m = LTRModel(LTRConfig(num_labels=L, hidden_size=D, plant_l2r_head="mha", plant_l2r_heads=H, plant_l2r_lsub=2,
                           label_chunk_size=16))
    m.ground_model = FakeLLM()
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        m.label_embeddings.weight.copy_(torch.randn(L, D, generator=g)); m.l2r_bq.copy_(0.5 * torch.randn(D, generator=g))
    m.lookup_table = torch.randint(0, 11, (V, L), generator=torch.Generator().manual_seed(3)).float()
    m.eval()
    with torch.no_grad():
        r = m(input_ids=ids, attention_mask=am)
    out["eval"] = {k: r[k].tolist() for k in ("head_logits", "labels")}; out["eval_loss"] = float(r["loss"])
    m.train(); torch.manual_seed(5)
    r = m(input_ids=ids, attention_mask=am); r["loss"].backward()
    out["train_loss"] = float(r["loss"]); out["train_labels"] = r["label_ids"].tolist()
    out["grad_wq"] = float(m.l2r_wq.grad.abs().sum())
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "l2r":   # learning2rank's parse of PLANT_FIX (padmask, notail) and its chunker
    import learning2rank as l2r
    class Tok:
        cls_token_id = None; bos_token_id = None; pad_token_id = 7; sep_token_id = None; eos_token_id = 8
        model_input_names = ["input_ids", "attention_mask"]
        def __call__(self, text, add_special_tokens=False, return_tensors="pt", return_attention_mask=True):
            n = int(text)
            return {"input_ids": torch.arange(100, 100 + n)[None], "attention_mask": torch.ones(1, n, dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=True):
            return "x"
    out["notail"] = l2r.L2R_NOTAIL; out["padmask"] = l2r.L2R_PADMASK
    for n_tok in (505, 510, 1015):
        ch = l2r.chunk_text(str(n_tok), False, "a;b", Tok(), max_length=512, overlap=10)
        out[f"chunks_{n_tok}"] = [int(c["attention_mask"].sum()) for c in ch]
    print("JSON" + json.dumps(out)); sys.exit(0)

def tiny_peft(b_scale=0.0, seed=4, max_pos=64):
    """A tiny Mistral with Stage 4's LoRA (q/k/v/o, r 16, alpha 32); b_scale > 0 gives every lora_B random values."""
    from transformers import MistralConfig, MistralForCausalLM
    from peft import LoraConfig, get_peft_model
    cfg = MistralConfig(vocab_size=V, hidden_size=D, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16, max_position_embeddings=max_pos)
    torch.manual_seed(0)
    base = MistralForCausalLM(cfg).eval()
    p = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
    if b_scale:
        gg = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, w in p.named_parameters():
                if "lora_B" in n:
                    w.copy_(b_scale * torch.randn(w.shape, generator=gg))
    return p

if which == "sigma":   # rd_measure_sigma's functions
    import numpy as np
    import rd_measure_sigma as rs
    # token set: nospec's (core.planted_keep); a chunk with only its two special tokens, and one with a single token
    am3 = torch.zeros(4, T, dtype=torch.long); am3[0] = 1; am3[1, :7] = 1; am3[2, :2] = 1; am3[3, :1] = 1
    out["keep_eq_core"] = bool(torch.equal(rs.nospec_keep(am3), core.planted_keep(am3)))
    out["keep_rows"] = rs.nospec_keep(am3).long().tolist()
    g = torch.Generator().manual_seed(2)
    h3 = torch.randn(4, T, D, generator=g); Q3 = torch.randn(L, D, generator=g)
    sd = rs.chunk_stds(h3, Q3, am3)
    s = torch.einsum("btd,nd->bnt", h3, Q3)
    out["std_vs_core"] = float((sd - core.planted_head_stds(s.permute(0, 2, 1)[:, None], am3)[:, 0]).abs().max())
    keep = rs.nospec_keep(am3)
    hand = torch.tensor([[float(s[b, l][keep[b]].std(unbiased=False)) for l in range(L)] for b in range(4)])
    out["std_vs_hand"] = float((sd - hand).abs().max()); out["std_shape"] = list(sd.shape)
    h4 = h3.clone(); h4[1, 10] = float("nan"); h4[2, 5] = float("inf"); h4[1, 0] = 1e30   # outside the set (pad / pos 0)
    out["std_blind_outside"] = bool(torch.equal(rs.chunk_stds(h4, Q3, am3), sd))
    # median, rounding, bands, legacy subsample
    rng = np.random.default_rng(0)
    x = rng.normal(1.627, 0.2, size=(24, 6)); x[0, 0] = np.nan
    smr = rs.summarise(x, band=np.array([0, 1, 1, 2, 2, 2]), legacy_bs=8)
    out["sum"] = smr; out["sum_ref_median"] = float(np.nanmedian(x))
    out["round"] = [rs.round_half(v) for v in (1.627, 1.74, 1.76, 1.25, 1.2499, 4.4)]
    out["sum_176"] = rs.summarise(np.full((3, 4), 1.76))["sigma"]
    try:
        rs.summarise(np.full((2, 2), np.nan)); out["allnan_raises"] = False
    except ValueError:
        out["allnan_raises"] = True
    # tau and PH
    out["ph"] = [rs.ph_for(1.5, 3), rs.ph_for(2.0, 3), rs.ph_for(1.0, "2.5"), rs.ph_for(0.5, 3)]
    out["tau"] = [rs.tau_for(1.5, 3), rs.fmt(rs.tau_for(1.5, 3))]
    bad = []
    for sg, mu in ((0, 3), (-1.5, 3), (float("nan"), 3), (1.5, 0), (1.5, -3), (1.5, "abc"), (1.5, float("inf"))):
        try:
            rs.ph_for(sg, mu); bad.append(False)
        except ValueError:
            bad.append(True)
    out["ph_bad_raise"] = bad
    # first dev chunks (multilabel_classify.chunk_text) and the measurement on a fake LTRModel
    import pandas as pd
    import multilabel_classify as mc
    class Tok:   # text = number of tokens
        cls_token_id = None; bos_token_id = None; pad_token_id = 7; sep_token_id = None; eos_token_id = 8
        model_input_names = ["input_ids", "attention_mask"]
        def __call__(self, text, add_special_tokens=False, return_tensors="pt", return_attention_mask=True):
            n = int(text)
            return {"input_ids": torch.arange(100, 100 + n)[None], "attention_mask": torch.ones(1, n, dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=True):
            return "x"
    csv = os.path.join(TMPD, "fake.csv")
    TC = 32   # chunk length here (chunk_text's window step is TC - 2 - overlap 10, so it must exceed 12)
    pd.DataFrame({"text": ["5", "600", "3", "12", "1000", "8", "9", "11"],
                  "labels": ["a", "b", "a;b", "c", "a", "b", "c", "a"],
                  "split": ["train", "dev", "test", "dev", "dev", "train", "dev", "dev"],
                  "is_valid": [False, True, True, True, True, False, True, True]}).to_csv(csv, index=False)
    ids5, msk5, rows5, skipped5 = rs.first_dev_chunks(csv, Tok(), 3, mc.chunk_text, max_length=TC)
    out["dev_rows"] = rows5; out["dev_skipped"] = skipped5; out["dev_real"] = msk5.sum(1).tolist()
    out["dev_ids_row0"] = ids5[0].tolist(); out["dev_ids_row1"] = ids5[1].tolist()
    ref_first = [mc.chunk_text(t, True, np.zeros(1, np.uint8), Tok(), TC, overlap=10)[0] for t in ("600", "12", "1000")]
    out["dev_eq_chunk_text"] = all(bool(torch.equal(ids5[i], c["input_ids"]) and torch.equal(msk5[i], c["attention_mask"]))
                                   for i, c in enumerate(ref_first))
    out["dev_all_rows"] = rs.first_dev_chunks(csv, Tok(), 9, mc.chunk_text, max_length=TC)[2]   # 5 dev docs, 9 asked
    csv0 = os.path.join(TMPD, "fake_nodev.csv")
    pd.DataFrame({"text": ["5"], "labels": ["a"], "split": ["train"], "is_valid": [False]}).to_csv(csv0, index=False)
    try:
        rs.first_dev_chunks(csv0, Tok(), 3, mc.chunk_text, max_length=TC); out["dev_none_raises"] = False
    except ValueError:
        out["dev_none_raises"] = True
    torch.manual_seed(1)
    lt = LTRModel(LTRConfig(num_labels=L, hidden_size=D)); lt.ground_model = FakeLLM(); lt.eval()
    got = rs.measure(lt, ids5, msk5, bs=2)
    hh = lt.ground_model(ids5, msk5).hidden_states[-1].detach()
    out["measure_vs_ref"] = float((got - rs.chunk_stds(hh, lt.label_embeddings.weight.detach(), msk5)).abs().max())
    out["measure_shape"] = list(got.shape)
    # the LoRA check on a tiny PEFT Mistral inside an LTRModel (Stage 5's object)
    x = torch.randint(0, V, (2, 10), generator=torch.Generator().manual_seed(2)); xm = torch.ones(2, 10, dtype=torch.long); xm[1, 7:] = 0
    def ltr(b_scale):
        torch.manual_seed(1)
        mm = LTRModel(LTRConfig(num_labels=L, hidden_size=D)); mm.ground_model = tiny_peft(b_scale); mm.eval()
        return mm
    def run_check(mm, sd_, expect):
        rep = rs.lora_report(mm, sd_); dl = rs.adapter_delta(mm, x, xm)
        try:
            return {"verdict": rs.check_lora(rep, dl, expect), "delta": dl["max_abs"], "rep": {k: rep[k] for k in
                    ("file_lora_tensors", "n_not_in_model", "n_not_in_file", "n_differ", "file_lora_B_max", "queries_equal")}}
        except ValueError as e:
            return {"raised": str(e)[:300], "delta": dl["max_abs"]}
    m0 = ltr(0.0); sd0 = {k: v.detach().clone() for k, v in m0.state_dict().items()}
    out["lora_zero_any"] = run_check(m0, sd0, "any"); out["lora_zero_zero"] = run_check(m0, sd0, "zero")
    out["lora_zero_nonzero"] = run_check(m0, sd0, "nonzero")
    m1 = ltr(0.05); sd1 = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    out["lora_b_any"] = run_check(m1, sd1, "any"); out["lora_b_nonzero"] = run_check(m1, sd1, "nonzero")
    out["lora_b_zero"] = run_check(m1, sd1, "zero")
    out["lora_not_loaded"] = run_check(m0, sd1, "any")           # the file has a trained LoRA, the model did not get it
    sd_miss = {k: v for k, v in sd1.items() if not k.endswith("layers.1.self_attn.o_proj.lora_B.default.weight")}
    out["lora_missing_key"] = run_check(m1, sd_miss, "any")
    sd_ren = {k.replace("lora_A.default", "lora_A.other"): v for k, v in sd1.items()}
    out["lora_renamed"] = run_check(m1, sd_ren, "any")
    sd_q = dict(sd1); sd_q["label_embeddings.weight"] = sd1["label_embeddings.weight"] + 1.0
    out["lora_queries_changed"] = run_check(m1, sd_q, "any")
    sd_bf = {k: (v.to(torch.bfloat16) if "lora_" in k else v) for k, v in sd1.items()}   # stored bf16 (Stage 4), model fp32
    with torch.no_grad():
        for n, w in m1.named_parameters():
            if "lora_" in n:
                w.copy_(w.to(torch.bfloat16).float())
    out["lora_bf16_file"] = run_check(m1, sd_bf, "nonzero")
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "qscale":   # A1: rd_measure_sigma.py --qscale_out, the spread and the gate
    import contextlib, io
    import numpy as np
    import pandas as pd
    import rd_measure_sigma as rs
    def hand_median(v):   # the median of the non-NaN values, written out
        v = sorted(float(t) for t in v if not math.isnan(t)); n = len(v)
        return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    # (a) qscale_from_stds on a (chunks, labels) matrix with NaNs: 9, 8 and 7 finite values per label
    x = np.random.default_rng(1).lognormal(0.4, 0.3, size=(9, 6)); x[0, 1] = np.nan; x[[2, 5], 4] = np.nan
    cls6 = ["a", "b", "c", "d", "e", "f"]; seen6 = np.array([1, 1, 0, 1, 1, 1], dtype=bool)
    qs = rs.qscale_from_stds(x, cls6, seen6)
    hand = np.array([hand_median(x[:, j]) for j in range(6)])
    out["u_sigma_l_diff"] = float(np.abs(qs["sigma_l"] - hand).max())
    out["u_sigma_bar_eq"] = qs["sigma_bar"] == rs.summarise(x)["sigma_median"]
    out["u_qspread_diff"] = abs(qs["qspread"] - float(np.percentile(hand[seen6], 75) / np.percentile(hand[seen6], 25)))
    out["u_seen"] = qs["seen"].tolist(); out["u_classes"] = qs["classes"]
    raised = []
    for xb in (np.where(np.arange(6) == 2, np.nan, x), np.where(np.arange(6) == 3, 0.0, x)):   # an all-NaN label, a zero one
        try:
            rs.qscale_from_stds(xb, cls6, seen6); raised.append(False)
        except ValueError:
            raised.append(True)
    out["u_bad_raise"] = raised
    out["gate"] = [rs.qgate(v) for v in (1.2, 1.4999, 1.5, 1.8)]
    gb = []
    for v in (float("nan"), 0.0, -1.0, float("inf")):
        try:
            rs.qgate(v); gb.append(False)
        except ValueError:
            gb.append(True)
    out["gate_bad_raise"] = gb
    # (b) the CLI end to end on a fake Stage 4 (tiny PEFT Mistral in an LTRModel, lora_B = 0, the queries in the file)
    class Tok:   # text = number of tokens
        cls_token_id = None; bos_token_id = None; pad_token_id = 7; sep_token_id = None; eos_token_id = 8
        model_input_names = ["input_ids", "attention_mask"]
        def __call__(self, text, add_special_tokens=False, return_tensors="pt", return_attention_mask=True):
            n = int(text)
            return {"input_ids": torch.arange(100, 100 + n)[None], "attention_mask": torch.ones(1, n, dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=True):
            return "x"
    import multilabel_classify as mc
    s4 = os.path.join(TMPD, "fake_s4_q"); os.makedirs(s4, exist_ok=True)
    torch.manual_seed(1)
    lt = LTRModel(LTRConfig(num_labels=L, hidden_size=D)); lt.ground_model = tiny_peft(0.0, max_pos=512); lt.eval()
    with torch.no_grad():
        lt.label_embeddings.weight.copy_(torch.randn(L, D, generator=torch.Generator().manual_seed(12)))
    torch.save({k: v.detach().clone() for k, v in lt.state_dict().items()}, os.path.join(s4, "pytorch_model.bin"))
    part_q = {"classes": cls6, "rare": {"a": 2, "c": 0}, "not_rare": {"b": 9, "d": 8, "e": 30, "f": 12}, "zero": {"c": 0}}
    pq = os.path.join(TMPD, "part_q.json"); json.dump(part_q, open(pq, "w"))
    csv = os.path.join(TMPD, "fake_q.csv")
    pd.DataFrame({"text": ["5", "40", "3", "25", "60", "8"], "labels": ["a", "b", "a;b", "c", "d", "e"],
                  "split": ["train", "dev", "test", "dev", "dev", "train"],
                  "is_valid": [False, True, True, True, True, False]}).to_csv(csv, index=False)
    mc.load_base_model_and_tokenizer = lambda path, model_name=None, **kw: (lt, Tok())   # Stage 5's loader, faked
    sj, qp = os.path.join(TMPD, "sigma_q.json"), os.path.join(TMPD, "qscale_q.pt")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rs.main(["--s4", s4, "--model", "fake/model", "--csv", csv, "--part", pq, "--n", "3", "--bs", "2",
                 "--expect_lora", "zero", "--autocast", "0", "--out", sj, "--qscale_out", qp])
    printed = buf.getvalue(); print(printed)
    Q = torch.load(qp, map_location="cpu", weights_only=False); J = json.load(open(sj))
    ids_q, msk_q, rows_q, _ = rs.first_dev_chunks(csv, Tok(), 3, mc.chunk_text)
    st = rs.measure(lt, ids_q, msk_q, bs=2, autocast=False).double().numpy()     # chunk_stds of the same 3 chunks, by batch
    hand_q = np.array([hand_median(st[:, j]) for j in range(L)])
    out["e_rows"] = rows_q; out["e_keys"] = sorted(Q)
    out["e_sigma_l_diff"] = float(np.abs(Q["sigma_l"].numpy() - hand_q).max()); out["e_sigma_l_dtype"] = str(Q["sigma_l"].dtype)
    out["e_classes"] = Q["classes"]; out["e_seen"] = Q["seen"].tolist()
    out["e_sigma_bar_eq_json"] = Q["sigma_bar"] == J["sigma_median"]
    out["e_sigma_bar_vs_hand"] = abs(Q["sigma_bar"] - float(np.median(st)))
    out["e_qspread"] = Q["qspread"]; out["e_json_qscale"] = J.get("qscale")
    out["e_qspread_vs_hand"] = abs(Q["qspread"] - float(np.percentile(hand_q[[0, 1, 3, 4, 5]], 75)
                                                         / np.percentile(hand_q[[0, 1, 3, 4, 5]], 25)))
    lines = printed.strip().splitlines()
    out["e_last_line"] = lines[-1]; out["e_qspread_lines"] = [l for l in lines if l.startswith("RD_QSPREAD ")]
    out["e_gate_file"] = list(rs.qgate_from_file(qp))
    out["e_sigma"] = J["sigma"]
    try:   # --qscale_out without --part is refused
        with contextlib.redirect_stderr(io.StringIO()):
            rs.main(["--s4", s4, "--model", "m", "--csv", csv, "--out", sj, "--qscale_out", qp])
        out["e_nopart"] = "ran"
    except SystemExit as e:
        out["e_nopart"] = f"exit {e.code}"
    print("JSON" + json.dumps(out)); sys.exit(0)
raise SystemExit(f"unknown WHICH {which}")
'''

TMPD = tempfile.mkdtemp(prefix="test_r3_")


def run(which, **env):
    e = dict(os.environ, WHICH=which, TMPD=TMPD)
    for k in ("PLANT_HEAD", "PLANT_BASE_HEAD", "PLANT_OPT", "PLANT_FIX", "PLANT_SCORER", "PLANT_SKIP_TEST", "PLANT_PLANTED",
              "PLANT_LORA_TRAIN", "PLANT_L2R_HEAD", "PLANT_L2R_FREEZE_LLM", "PLANT_L2R_TRUNK", "PLANT_QSCALE"):
        e.pop(k, None)
    e.update(env)
    p = subprocess.run([sys.executable, "-c", CHILD], env=e, capture_output=True, text=True, cwd=HERE)
    line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
    if not line:
        print(p.stdout[-3000:], p.stderr[-4000:])
        raise SystemExit(f"child failed: {which} {env}")
    return json.loads(line[0][4:]), p.stdout


ok = True
FAILED = []   # the names of the checks that failed, for the pytest message
def check(name, cond):
    global ok
    ok &= bool(cond)
    if not cond:
        FAILED.append(name)
    print(("PASS " if cond else "FAIL ") + name)


def _reset():
    global ok
    ok = True
    FAILED.clear()


def missing_runners():
    return [f for f in RUNNERS if not os.path.exists(os.path.join(HERE, f))]


def checks_python():
    """P0, P1, P2, S and the Python half of Q."""
    # ---- P0: padmask unset = as run
    for fix in (None, "idcg,notail"):
        tag = f"PLANT_FIX={fix}" if fix else "PLANT_FIX unset"
        u, _ = run("s4", **({"PLANT_FIX": fix} if fix else {}))
        if fix is None:
            print(f"INFO xcube from {u['xcube']}")
        check(f"P0 {tag}: padmask off; logits = bmm(h, E^T) and labels = lookup[ids] at every position, padding included",
              not u["padmask_on"] and u["logits_real_eq"] and u["logits_pad_asrun"] and u["labels_real_eq"] and u["labels_pad_asrun"]
              and u["keys"] == ["hidden_states", "labels", "logits", "loss"])
        check(f"P0 {tag}: loss = chunked_approxNDCG_loss as run (exact: {u['loss']:.6f})", u["loss"] == u["ref_asrun"])
        check(f"P0 {tag}: as run, padding carries grades ({u['pad_grades_asrun_sum']:.0f}), changes the loss when its hidden "
              f"states change ({u['pad_loss_diff']:.2e}) and gets gradient ({u['grad_pad_max']:.2e})",
              u["pad_grades_asrun_sum"] > 0 and u["pad_loss_diff"] > 1e-6 and u["grad_pad_max"] > 0)
        check(f"P0 {tag}: candidate mode as run", abs(u["cand_loss"] - u["cand_ref"]) < 1e-6 and u["cand_logits_eq"])
        check(f"P0 {tag}: Stage 5's view (lookup_table None): logits = bmm, no loss", u["s5_keys"] == ["hidden_states", "logits"]
              and u["s5_logits_eq"])
        if fix is None:
            u0 = u
        else:
            check("P0 PLANT_FIX=idcg,notail: same logits/labels as unset; the loss differs only by the ideal-DCG normaliser",
                  u["loss"] != u0["loss"] and u["ref_asrun"] == u["loss"])

    # ---- P1: padmask
    for fix in ("idcg,notail,padmask", "padmask"):
        p, _ = run("s4", PLANT_FIX=fix)
        tag = f"PLANT_FIX={fix}"
        check(f"P1 {tag}: padmask on; padding logits -1e4 and grades 0; real positions = bmm / lookup",
              p["padmask_on"] and p["logits_pad_m1e4"] and p["labels_pad_zero"] and p["logits_real_eq"] and p["labels_real_eq"])
        check(f"P1 {tag}: loss = chunked_approxNDCG_loss on the masked tensors (exact) = hand-written approxNDCG over the real "
              f"tokens only ({p['loss']:.6f} vs {p['ref_trunc']:.6f}); differs from the as-run loss ({p['ref_asrun']:.6f})",
              p["loss"] == p["ref_masked"] and abs(p["loss"] - p["ref_trunc"]) < 1e-6 and abs(p["loss"] - p["ref_asrun"]) > 1e-4)
        check(f"P1 {tag}: changing the hidden states at padding (by up to {p['pad_hidden_changed']:.0f}) leaves the loss and "
              f"the real logits unchanged (exactly)", p["pad_hidden_changed"] > 10 and p["pad_loss_diff"] == 0.0
              and p["pad_noise_real_logits_eq"])
        check(f"P1 {tag}: zero gradient at the padding hidden states, non-zero at real ones ({p['grad_real_max']:.2e}); "
              f"finite gradient at the queries", p["grad_pad_max"] == 0.0 and p["grad_real_max"] > 0 and p["emb_grad_ok"])
        check(f"P1 {tag}: candidate mode masks padding the same way", abs(p["cand_loss"] - p["cand_ref"]) < 1e-6
              and p["cand_logits_eq"])
        check(f"P1 {tag}: bf16 autocast: padding logits {p['bf16_pad_values']} (-1e4 in bf16), finite loss, unchanged by the "
              f"padding hidden states", p["bf16_dtype"] == "torch.bfloat16" and p["bf16_pad_values"] == [-9984.0]
              and p["bf16_loss_finite"] and p["bf16_pad_loss_diff"] == 0.0)
        check(f"P1 {tag}: Stage 5's view (lookup_table None) is unchanged: logits = bmm, no -1e4, no loss",
              p["s5_keys"] == ["hidden_states", "logits"] and p["s5_logits_eq"])
        if fix == "idcg,notail,padmask":
            pm = p

    # ---- P2: the planted-MHA path, Stage 5, learning2rank
    a_, _ = run("mha", PLANT_FIX="idcg,notail")
    b_, _ = run("mha", PLANT_FIX="idcg,notail,padmask")
    check("P2 planted MHA: identical head logits, grades, eval and training losses and gradient with and without padmask",
          a_["eval"] == b_["eval"] and a_["eval_loss"] == b_["eval_loss"] and a_["train_loss"] == b_["train_loss"]
          and a_["train_labels"] == b_["train_labels"] and a_["grad_wq"] == b_["grad_wq"])
    mc_, _ = run("mc", PLANT_FIX="idcg,logits32,notail,padmask")
    check(f"P2 Stage 5 (multilabel_classify) rejects PLANT_FIX padmask: {mc_.get('msg', '')}", mc_["raised"])
    l0, l0_out = run("l2r")
    ln, ln_out = run("l2r", PLANT_FIX="idcg,notail")
    lp, lp_out = run("l2r", PLANT_FIX="idcg,notail,padmask")
    check("P2 learning2rank: L2R_PADMASK off when unset and with idcg,notail; on with idcg,notail,padmask (and the [l2r fix] line)",
          l0["padmask"] is False and ln["padmask"] is False and lp["padmask"] is True
          and "[l2r fix] PLANT_FIX padmask" in lp_out and "[l2r fix] PLANT_FIX padmask" not in ln_out + l0_out)
    check("P2 learning2rank: Stage 4's chunker with padmask = with idcg,notail (505 -> [507], 510 -> [512], 1015 -> 3 windows); "
          "unset keeps the tail chunk", {k: v for k, v in lp.items() if k.startswith("chunks")} == {k: v for k, v in ln.items() if k.startswith("chunks")}
          and ln["chunks_505"] == [507] and l0["chunks_505"] == [507, 7] and lp["notail"] and not l0["notail"])

    # ---- S: the sigma measurement
    s, _ = run("sigma")
    check("S token set = nospec's = core.planted_keep (padding, position 0 and the last real token out; fallback position 0)",
          s["keep_eq_core"] and s["keep_rows"][2] == [1] + [0] * 11 and s["keep_rows"][3] == [1] + [0] * 11)
    check(f"S chunk_stds = core.planted_head_stds (max diff {s['std_vs_core']:.1e}) = a hand loop of population stds "
          f"({s['std_vs_hand']:.1e}); blind to nan / inf / 1e30 outside the set", s["std_vs_core"] < 1e-5
          and s["std_vs_hand"] < 1e-5 and s["std_blind_outside"] and s["std_shape"] == [4, 6])
    sm = s["sum"]
    check(f"S summarise: median over every finite (chunk, label) pair ({sm['sigma_median']:.4f}), rounded to 0.5 -> "
          f"{sm['sigma']}; 1 non-finite pair left out; bands", abs(sm["sigma_median"] - s["sum_ref_median"]) < 1e-12
          and sm["sigma"] == 1.5 and sm["nonfinite_pairs"] == 1 and sm["pairs"] == 144
          and sorted(sm["by_band"]) == ["1-7", "8+", "never"] and sm["by_band"]["never"]["pairs"] == 23
          and sm["legacy_subsample_median"] is not None)
    check(f"S rounding to 0.5: {s['round']}; 1.76 everywhere -> {s['sum_176']}; all-NaN raises",
          s["round"] == [1.5, 1.5, 2.0, 1.0, 1.0, 4.5] and s["sum_176"] == 2.0 and s["allnan_raises"])
    check(f"S PH from sigma: {s['ph']}", s["ph"] == ["nospec,temp=4.5", "nospec,temp=6", "nospec,temp=2.5", "nospec,temp=1.5"]
          and s["tau"] == [4.5, "4.5"])
    check("S tau_for rejects sigma <= 0 / NaN and TAU_SIGMA_MULT <= 0 / non-numeric / inf", all(s["ph_bad_raise"]))
    check(f"S first dev chunks: the first 3 dev rows in file order {s['dev_rows']}, as multilabel_classify.chunk_text builds "
          f"them (real tokens {s['dev_real']}: first token, text, last token, right padding); fewer dev documents than asked "
          f"-> all of them {s['dev_all_rows']}; no dev document raises",
          s["dev_rows"] == [1, 3, 4] and s["dev_eq_chunk_text"] and s["dev_real"] == [32, 14, 32]
          and s["dev_ids_row0"][0] == 7 and s["dev_ids_row0"][-1] == 8
          and s["dev_ids_row1"] == [7] + list(range(100, 112)) + [8] + [0] * 18
          and s["dev_all_rows"] == [1, 3, 4, 6, 7] and s["dev_none_raises"])
    check(f"S measure() on a fake LTRModel = chunk_stds of its hidden states and queries (max diff {s['measure_vs_ref']:.1e})",
          s["measure_vs_ref"] < 1e-6 and s["measure_shape"] == [3, 6])
    lz, lb = s["lora_zero_any"], s["lora_b_any"]
    check(f"S LoRA check, B = 0: '{lz.get('verdict')}' (delta h {lz['delta']}); also with expect zero; expect nonzero raises",
          lz.get("verdict", "").startswith("zero") and lz["delta"] == 0.0 and lz["rep"]["file_lora_tensors"] == 16
          and "verdict" in s["lora_zero_zero"] and "raised" in s["lora_zero_nonzero"])
    check(f"S LoRA check, B != 0: '{lb.get('verdict')}' (delta h {lb['delta']:.3g}); also with expect nonzero; expect zero raises",
          lb.get("verdict", "").startswith("applied") and lb["delta"] > 1e-4 and "verdict" in s["lora_b_nonzero"]
          and "raised" in s["lora_b_zero"])
    check("S LoRA check raises when the trained LoRA did not reach the model, a key is missing or renamed, or the queries differ",
          all("raised" in s[k] for k in ("lora_not_loaded", "lora_missing_key", "lora_renamed", "lora_queries_changed")))
    check("S LoRA check: a bf16 file loaded into fp32 LoRA (Stage 4 -> Stage 5) passes", "verdict" in s["lora_bf16_file"])

    # ---- Q: A1, rd_measure_sigma.py --qscale_out and the QNORM=1 gate
    q, q_out = run("qscale")
    check(f"Q qscale_from_stds: sigma_l = a hand-computed per-label median over the chunks' non-NaN values (9, 8 and 7 values; "
          f"max diff {q['u_sigma_l_diff']:.1e}); sigma_bar = summarise's sigma_median; spread = q75/q25 over the seen labels",
          q["u_sigma_l_diff"] < 1e-12 and q["u_sigma_bar_eq"] and q["u_qspread_diff"] < 1e-12
          and q["u_seen"] == [True, True, False, True, True, True] and q["u_classes"] == ["a", "b", "c", "d", "e", "f"])
    check("Q qscale_from_stds raises for a label whose sigma_l is NaN (never seen, too) or 0", q["u_bad_raise"] == [True, True])
    check(f"Q gate: {q['gate']} for spreads 1.2, 1.4999, 1.5, 1.8 (train iff >= 1.5); NaN, 0, -1, inf raise",
          q["gate"] == ["skip", "skip", "train", "train"] and all(q["gate_bad_raise"]))
    check(f"Q --qscale_out end to end (fake Stage 4, 3 dev first chunks, rows {q['e_rows']}): the saved sigma_l = a hand-computed "
          f"per-label median of chunk_stds (max diff {q['e_sigma_l_diff']:.1e}, {q['e_sigma_l_dtype']})",
          q["e_sigma_l_diff"] < 1e-12 and q["e_sigma_l_dtype"] == "torch.float64" and q["e_rows"] == [1, 3, 4])
    check("Q --qscale_out: classes = the partition's, seen = not in its zero list; sigma_bar = --out's sigma_median (unrounded) = "
          "the median of every (chunk, label) std",
          q["e_classes"] == ["a", "b", "c", "d", "e", "f"] and q["e_seen"] == [True, True, False, True, True, True]
          and q["e_sigma_bar_eq_json"] and q["e_sigma_bar_vs_hand"] == 0.0
          and {"classes", "sigma_l", "sigma_bar", "seen", "qspread"} <= set(q["e_keys"]))
    check(f"Q --qscale_out: 'RD_QSPREAD {q['e_qspread']!r}' printed (q75/q25 over the seen labels, = by hand), before the last line "
          f"'{q['e_last_line']}'; --out holds the summary; the gate reads the same spread from the file",
          q["e_qspread_lines"] == [f"RD_QSPREAD {q['e_qspread']!r}"] and q["e_qspread_vs_hand"] < 1e-12
          and q["e_last_line"].startswith("RD_SIGMA ") and q["e_json_qscale"]["qspread"] == q["e_qspread"]
          and q["e_gate_file"][0] == q["e_qspread"] and q["e_gate_file"][1] == ("train" if q["e_qspread"] >= 1.5 else "skip"))
    check(f"Q --qscale_out without --part is refused ({q['e_nopart']})", q["e_nopart"] == "exit 2")


def checks_runners():
    """T and the runner half of Q: the shell runners of the R3 arms (not part of the public release)."""
    # ---- T: the tau automation (rd_tau_sigma.sh) and the runners' syntax
    for f in ("rd_arm.sbatch", "rd_s4r3.sbatch", "rd_cod_r3.sbatch", "rd_tau_sigma.sh"):
        p_ = subprocess.run(["bash", "-n", os.path.join(HERE, f)], capture_output=True, text=True)
        check(f"T bash -n {f}", p_.returncode == 0)


    def tau_case(sigma, mult, extra=""):
        d = tempfile.mkdtemp(dir=TMPD)
        sj = os.path.join(d, "fake_sigma.json")
        if sigma is not None:
            json.dump({"sigma": sigma}, open(sj, "w"))
        mult_line = "" if mult is None else f"TAU_SIGMA_MULT={mult}; "
        script = (f"set -euo pipefail; {mult_line}source rd_tau_sigma.sh; {extra}"
                  f'rd_tau_sigma /fake/s4 fake/model /fake.csv "" "{d}" "" "{sj}" || exit 7; '
                  'echo "OUT PH=$PH SIGMA=$RD_SIGMA TAU=$RD_TAU"; env | grep -E "^(PH|RD_SIGMA|RD_TAU)=" | sort | tr "\\n" " "')
        env = {k: v for k, v in os.environ.items() if k not in ("TAU_SIGMA_MULT", "PH", "RD_SIGMA", "RD_TAU", "SIGMA_EXPECT_LORA")}
        p_ = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=HERE, env=env)
        tl = open(os.path.join(d, "timeline.txt")).read() if os.path.exists(os.path.join(d, "timeline.txt")) else ""
        return p_.returncode, p_.stdout, tl


    rc, so, tl = tau_case(1.5, 3)
    check(f"T rd_tau_sigma, sigma 1.5 x 3: PH=nospec,temp=4.5 (W1-D's), RD_SIGMA, RD_TAU exported, logged ({tl.strip().splitlines()[-1][27:]})",
          rc == 0 and "OUT PH=nospec,temp=4.5 SIGMA=1.5 TAU=4.5" in so and "PH=nospec,temp=4.5 RD_SIGMA=1.5 RD_TAU=4.5" in so
          and "sigma=1.5" in tl and "tau=4.5" in tl and "PH=nospec,temp=4.5" in tl)
    rc, so, tl = tau_case(2.0, 3)
    check("T rd_tau_sigma, sigma 2 x 3: PH=nospec,temp=6", rc == 0 and "OUT PH=nospec,temp=6 SIGMA=2 TAU=6" in so)
    rc, so, tl = tau_case(1.5, 2.5)
    check("T rd_tau_sigma, sigma 1.5 x 2.5: PH=nospec,temp=3.75", rc == 0 and "OUT PH=nospec,temp=3.75 " in so)
    for name, args in (("TAU_SIGMA_MULT unset", (1.5, None)), ("TAU_SIGMA_MULT=0", (1.5, 0)), ("TAU_SIGMA_MULT=abc", (1.5, "abc")),
                       ("sigma 0 in the measurement", (0.0, 3)), ("no measurement file", (None, 3))):
        rc, so, tl = tau_case(*args)
        check(f"T rd_tau_sigma fails (the caller exits) with {name}", rc == 7 and "OUT PH" not in so and "FAILED" in tl)
    rc, so, tl = tau_case(1.5, 3, extra="PH=stale; ")
    check("T rd_tau_sigma overwrites a stale PH", rc == 0 and "OUT PH=nospec,temp=4.5 " in so)
    arm = open(os.path.join(HERE, "rd_arm.sbatch")).read()
    check("T rd_arm.sbatch: TAU_SIGMA_MULT only with ARM=ptemp and without PH, measured on S4DIR (Qwen3-8B, EURLEX dev) before "
          "the arm's case statement",
          'if [ -n "${TAU_SIGMA_MULT:-}" ]; then' in arm and '[ "$ARM" = ptemp ] ||' in arm and '[ -z "${PH:-}" ] ||' in arm
          and 'rd_tau_sigma "$S4" Qwen/Qwen3-8B "$HOME/.xcube/data/eurlex57k/eurlex57k_full.csv" "$LP" "$LOG" "" || exit 1' in arm
          and arm.index("rd_tau_sigma \"$S4\"") < arm.index('case "$ARM" in'))

    # ---- Q (runner half): the QNORM=1 gate in rd_tau_sigma.sh / rd_qnorm_gate and rd_arm.sbatch
    sys.path.insert(0, HERE)
    import torch                   # noqa: E402  (the fake qscale files)
    import rd_measure_sigma as rsp  # noqa: E402


    def qnorm_case(seen_sigma, stored=None, write=True, call_tau=True):
        """rd_tau_sigma (reuse mode, sigma 1.5, TAU_SIGMA_MULT 3) with a fake qscale file, then rd_qnorm_gate."""
        d = tempfile.mkdtemp(dir=TMPD)
        sj, qs = os.path.join(d, "fake_sigma.json"), os.path.join(d, "qscale.pt")
        json.dump({"sigma": 1.5}, open(sj, "w"))
        if write:
            sl, seen = list(seen_sigma) + [0.2], [True] * len(seen_sigma) + [False]   # one never-seen label, outside the spread
            torch.save({"classes": [f"c{i}" for i in range(len(sl))], "sigma_l": torch.tensor(sl, dtype=torch.float64),
                        "sigma_bar": 1.5, "seen": torch.tensor(seen),
                        "qspread": rsp.qspread(sl, seen) if stored is None else stored}, qs)
        tau = f'rd_tau_sigma /fake/s4 fake/model /fake.csv "" "{d}" "" "{sj}" "{qs}" || exit 7; ' if call_tau else ""
        script = (f"set -euo pipefail; TAU_SIGMA_MULT=3; source rd_tau_sigma.sh; {tau}"
                  f'QRC=0; rd_qnorm_gate "{d}" "{qs}" || QRC=$?; '
                  'echo "OUT rc=$QRC PH=${PH:-} QS=${PLANT_QSCALE:-none} SPREAD=${RD_QSPREAD:-} GATE=${RD_QGATE:-}"; '
                  'env | grep -E "^(PH|PLANT_QSCALE)=" | sort | tr "\\n" " "')
        env = {k: v for k, v in os.environ.items() if k not in ("TAU_SIGMA_MULT", "PH", "RD_SIGMA", "RD_TAU", "SIGMA_EXPECT_LORA",
                                                                 "PLANT_QSCALE", "RD_QSPREAD", "RD_QGATE", "QNORM")}
        p_ = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=HERE, env=env)
        tl = open(os.path.join(d, "timeline.txt")).read() if os.path.exists(os.path.join(d, "timeline.txt")) else ""
        mk = os.path.join(d, "qnorm_skipped")
        return p_.returncode, p_.stdout, tl, (open(mk).read() if os.path.exists(mk) else None), qs


    rc, so, tl, mk, qs = qnorm_case([1.0, 1.0, 1.5, 2.0, 2.0])
    check(f"T rd_qnorm_gate, spread 2.0: trains; exports PLANT_QSCALE=<qscale> and PH=nospec,temp=4.5,qnorm; logged; no marker",
          rc == 0 and f"OUT rc=0 PH=nospec,temp=4.5,qnorm QS={qs} SPREAD=2.0 GATE=train" in so
          and f"PH=nospec,temp=4.5,qnorm PLANT_QSCALE={qs}" in so and "RD_QSPREAD=2.0" in tl
          and f"qnorm: RD_QSPREAD=2.0 >= 1.5; PLANT_QSCALE={qs} PH=nospec,temp=4.5,qnorm" in tl and mk is None)
    rc, so, tl, mk, qs = qnorm_case([1.0, 1.0, 1.25, 1.5, 1.5])
    check("T rd_qnorm_gate, spread exactly 1.5: trains", rc == 0 and "OUT rc=0 PH=nospec,temp=4.5,qnorm " in so and mk is None)
    rc, so, tl, mk, qs = qnorm_case([1.0, 1.1, 1.2, 1.3, 1.4])
    check(f"T rd_qnorm_gate, spread 1.18 < 1.5: returns 3 (the job exits 0 before training); PH unchanged, no PLANT_QSCALE; the "
          f"SKIPPED line in the timeline and in the marker qnorm_skipped",
          rc == 0 and "OUT rc=3 PH=nospec,temp=4.5 QS=none SPREAD=1.18" in so and "GATE=skip" in so and "PLANT_QSCALE=" not in so
          and mk is not None and "qnorm SKIPPED: RD_QSPREAD=1.18" in mk and mk.strip() in tl)
    for name, kw in (("no qscale file", dict(write=False)), ("a stored spread that differs from its sigma_l", dict(stored=9.9))):
        rc, so, tl, mk, qs = qnorm_case([1.0, 1.0, 1.5, 2.0, 2.0], **kw)
        check(f"T rd_tau_sigma with QSCALE fails (the caller exits) with {name}", rc == 7 and "OUT rc" not in so
              and "qscale FAILED" in tl)
    rc, so, tl, mk, qs = qnorm_case([1.0, 1.0, 1.5, 2.0, 2.0], call_tau=False)
    check("T rd_qnorm_gate without rd_tau_sigma's outputs fails (returns 1, FAILED line)", "OUT rc=1 " in so and "qnorm FAILED" in tl)
    check("T rd_arm.sbatch QNORM=1: checked before R is used (ARM=ptemp and TAU_SIGMA_MULT only); the same sigma pass writes "
          "$LOG/qscale.pt; rd_qnorm_gate's skip exits 0 before training; PLANT_QSCALE unset at the start; before the arm's case",
          arm.index('case "${QNORM:-}" in') < arm.index("R=${R:-")
          and 'rd_tau_sigma "$S4" Qwen/Qwen3-8B "$HOME/.xcube/data/eurlex57k/eurlex57k_full.csv" "$LP" "$LOG" "" "" "$LOG/qscale.pt" || exit 1' in arm
          and 'QRC=0; rd_qnorm_gate "$LOG" "$LOG/qscale.pt" || QRC=$?' in arm and '[ "$QRC" != 3 ] || exit 0' in arm
          and "unset PLANT_HEAD PLANT_BASE_HEAD PLANT_OPT PLANT_FIX PLANT_SCORER PLANT_PLANTED PLANT_LORA_TRAIN PLANT_QSCALE\n" in arm
          and arm.index("rd_qnorm_gate") < arm.index('case "$ARM" in'))


    def arm_dry(**env):
        """bash rd_arm.sbatch with a root that does not exist: it stops at the QNORM check, or at the root's venv."""
        e = {"PATH": os.environ["PATH"], "R": "/nonexistent_root_of_test_r3", **env}
        p_ = subprocess.run(["bash", os.path.join(HERE, "rd_arm.sbatch")], capture_output=True, text=True, env=e, cwd=TMPD)
        return p_.returncode, p_.stdout + p_.stderr


    for name, env_ in (("ARM=base", dict(SEED="1", ARM="base", QNORM="1", TAU_SIGMA_MULT="3")),
                       ("no TAU_SIGMA_MULT", dict(SEED="1", ARM="ptemp", QNORM="1")),
                       ("QNORM=2", dict(SEED="1", ARM="ptemp", QNORM="2", TAU_SIGMA_MULT="3"))):
        rc, txt = arm_dry(**env_)
        check(f"T rd_arm.sbatch refuses QNORM with {name} (exit 2, before anything is created): {txt.strip()!r}",
              rc == 2 and "QNORM" in txt)
    rc, txt = arm_dry(SEED="1", ARM="ptemp", QNORM="1", TAU_SIGMA_MULT="3")
    check("T rd_arm.sbatch accepts QNORM=1 with ARM=ptemp and TAU_SIGMA_MULT (it stops only at the fake root's venv)",
          rc == 1 and "QNORM" not in txt and "venv/bin/activate" in txt)


def main():
    _reset()
    checks_python()
    if missing_runners():
        print(f"SKIP T and the runner half of Q: {missing_runners()} not in {HERE}")
    else:
        checks_runners()
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


def test_r3():
    _reset()
    checks_python()
    assert ok, "failed checks:\n" + "\n".join(FAILED)


def test_r3_runners():
    if missing_runners():
        pytest.skip(f"needs the cluster runners {missing_runners()} in scripts/, which are not part of the public release")
    _reset()
    checks_runners()
    assert ok, "failed checks:\n" + "\n".join(FAILED)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
