"""CPU test of wave 2 (planted multi-head attention, docs/design-paths/planted-mha.md) and rule R1 (section 4).

    pytest tests/test_planted_mha.py          (or, without pytest: python tests/test_planted_mha.py)

Tiny fake models: a deterministic token -> hidden-state map (the same in every child, so Stage 4 and Stage 5 see the
same hidden states) and a tiny random Mistral for R1 and PLANT_LORA_TRAIN. Each case runs in a fresh interpreter,
because the switches are read when the modules are imported. Checks:
  0  unset switches are the code as run: LTRModel's parameters, initialisation draw, logits and loss; Stage 4's chunker
     (also with PLANT_FIX=idcg, as the stored Stage 4 runs); learning2rank.define_model's config; Stage 2's head
  1  the Stage 4 head is the Stage 5 head: softmax over real tokens of Stage 4's per-head logits = the per-head weights of
     F.multi_head_attention_forward after the Stage 5 load (c_h = 1)
  2  masking: changing the hidden states at padding leaves the loss unchanged; special tokens and padding carry grade 0
  3  the loss = mean over (chunk, label, head) of a hand-written approxNDCG (ideal DCG; rows without a positive grade and
     left-out labels excluded); negating one head's logits raises it; training ranks 1/lsub of the planted labels
  4  b_k gets zero gradient
  5  the Stage 5 load: e (left-out rows 0), c_h W_q, W_k, c_h b_q, b_k; W_v, b_v, out_proj, boost, classifier and the trunk
     are the baseline's (built with the same seed, no switch); per-head logit std on the measurement batch = s_h
  6  mismatches raise (classes, num_labels, missing file, bad switches)
  7  Stage 5's forward is the baseline's (nn.MultiheadAttention + readout reference)
  R1 Stage 4's PEFT model with the copied Stage 1 LoRA gives the hidden states of PeftModel.from_pretrained(base,
     stage1_dir), in float32 and as Stage 4 builds it (cast to bfloat16); mismatching adapters raise
  PLANT_LORA_TRAIN=q,v: only the q/v LoRA trains (Stage 2 head and the PLANT path); unset: every LoRA tensor
  planted_head.pt: learning2rank.setup_planted_mha / write_planted_head / head_ndcg_at_k, and Stage 4's reload path
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.slow   # about 15 fresh interpreters: a minute or two on a laptop

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")

CHILD = r'''
import copy, json, math, os, sys, types
import torch, torch.nn as nn, torch.nn.functional as F
sys.argv = ["x"]
which = os.environ["WHICH"]; TMPD = os.environ["TMPD"]
if which in ("base5", "s5", "lora", "rejmc"):
    import multilabel_classify as mc
if which in ("unset", "fix", "rejl2r", "r1", "w"):
    import learning2rank as l2r
from xcube.l2r.models.core import (LTRConfig, LTRModel, planted_head_state, planted_head_stds, chunked_approxNDCG_loss)

B, T, D, L, H, V = 2, 12, 64, 6, 8, 1000
DH = D // H
torch.manual_seed(0)
ids = torch.randint(0, V, (B, T)); am = torch.ones(B, T, dtype=torch.long); am[1, 8:] = 0
y = torch.zeros(B, L); y[0, 1] = 1; y[1, 3] = 1
CLASSES = [f"c{i}" for i in range(L)]
out = {}

class FakeLLM(nn.Module):
    """token id -> hidden state; the same map in every child (own generator). Stage 2's base model, Stage 4's ground model."""
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=D, model_type="qwen3", _name_or_path="fake")
        self.model = types.SimpleNamespace(model=types.SimpleNamespace(name_or_path="fake"))
        self.lin = nn.Linear(D, D)
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(D, D, generator=g) * 3 / D ** 0.5); self.lin.bias.copy_(torch.randn(D, generator=g))
        self.pad_noise = 0.0
    def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
        h = self.lin(F.one_hot(input_ids % D, D).float())
        if self.pad_noise and attention_mask is not None:
            h = h + self.pad_noise * torch.randn_like(h) * (attention_mask == 0)[..., None]
        return types.SimpleNamespace(hidden_states=[h, h])

def make_s4(lsub=8, chunk=256):
    torch.manual_seed(1)
    m = LTRModel(LTRConfig(num_labels=L, hidden_size=D, plant_l2r_head="mha", plant_l2r_heads=H, plant_l2r_lsub=lsub,
                           label_chunk_size=chunk))
    m.ground_model = FakeLLM()
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():   # planted-looking tensors (the init's e has std 0.01 and b_q = 0: nearly uniform attention)
        m.label_embeddings.weight.copy_(torch.randn(L, D, generator=g)); m.l2r_bq.copy_(0.5 * torch.randn(D, generator=g))
    return m

def nonspecial(am_):
    k = am_.bool().clone(); k[:, 0] = False; k[torch.arange(am_.size(0)), am_.sum(1) - 1] = False
    return k

def approx_ndcg(s, g):   # hand-written: hat_i = 0.5 + sum_j sigmoid(10 (s_j - s_i)); ideal-DCG normaliser
    hat = 0.5 + torch.sigmoid(10 * (s[None, :] - s[:, None])).sum(1)
    dcg = (g / torch.log2(1 + hat)).sum()
    idcg = (torch.sort(g, descending=True).values / torch.log2(torch.arange(g.numel()).float() + 2)).sum()
    return dcg / idcg

def hand_loss(head_logits, lab, lookup, on):
    vals = []
    ns = nonspecial(am)
    for b in range(B):
        for h in range(H):
            for j, l in enumerate(lab):
                if not on[l]:
                    continue
                g_ = lookup[ids[b], l] * ns[b]
                if g_.sum() > 0:
                    vals.append(approx_ndcg(head_logits[b, h, :, j], g_))
    return float(-torch.stack(vals).mean()), len(vals)

class Tok:   # Stage 4's chunker test tokenizer: text = number of tokens
    cls_token_id = None; bos_token_id = None; pad_token_id = 7; sep_token_id = None; eos_token_id = 8
    model_input_names = ["input_ids", "attention_mask"]
    def __call__(self, text, add_special_tokens=False, return_tensors="pt", return_attention_mask=True):
        n = int(text)
        return {"input_ids": torch.arange(100, 100 + n)[None], "attention_mask": torch.ones(1, n, dtype=torch.long)}
    def decode(self, ids, skip_special_tokens=True):
        return "x"

if which == "unset":   # 0: the code as run
    from torch.nn.init import trunc_normal_
    from ptranking.ltr_adhoc.eval.eval_utils import LABEL_TYPE
    torch.manual_seed(1)
    m = LTRModel(LTRConfig(num_labels=L, hidden_size=D))
    torch.manual_seed(1); ref = nn.Embedding(L, D); trunc_normal_(ref.weight, std=0.01)
    out["init_same_draw"] = bool(torch.equal(m.label_embeddings.weight, ref.weight))
    out["params"] = sorted(n for n, _ in m.named_parameters()); out["buffers"] = sorted(n for n, _ in m.named_buffers())
    m.ground_model = FakeLLM()
    lookup = torch.randint(0, 11, (V, L), generator=torch.Generator().manual_seed(3)).float()
    m.lookup_table = lookup
    r = m(input_ids=ids, attention_mask=am)
    h = m.ground_model(ids, am).hidden_states[-1]
    lg = torch.bmm(h, m.label_embeddings.weight[None].expand(B, -1, -1).transpose(1, 2))
    out["logits_eq"] = bool(torch.equal(r["logits"], lg)); out["keys"] = sorted(r)
    out["loss"] = float(r["loss"])
    out["ref_loss"] = float(chunked_approxNDCG_loss(lg, lookup[ids], label_chunk_size=256, label_type=LABEL_TYPE.Permutation, gpu=False))
    out["l2r_head"] = l2r.PLANT_L2R_HEAD; out["notail"] = l2r.L2R_NOTAIL
    from transformers import MistralConfig
    fb = FakeLLM(); fb.config = MistralConfig(hidden_size=D, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
                                              intermediate_size=128, vocab_size=V)
    mm = l2r.define_model(fb, L, lookup)
    out["define_model_keys"] = sorted(k for k in mm.config.to_dict() if k.startswith("plant_l2r"))
    out["define_model_params"] = sorted(n for n, _ in mm.named_parameters() if not n.startswith("ground_model."))
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "fix":   # Stage 4's chunker under PLANT_FIX
    out["notail"] = l2r.L2R_NOTAIL
    for n_tok in (505, 510, 1015):
        ch = l2r.chunk_text(str(n_tok), False, "a;b", Tok(), max_length=512, overlap=10)
        out[f"chunks_{n_tok}"] = [int(c["attention_mask"].sum()) for c in ch]
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "rejl2r":   # PLANT_L2R_HEAD / PLANT_L2R_TRUNK validation (the parser reads the environment when called)
    cases = [("mha without PLANT_L2R_FREEZE_LLM", {"PLANT_L2R_HEAD": "mha"}, True),
             ("lsub=0", {"PLANT_L2R_HEAD": "mha,lsub=0", "PLANT_L2R_FREEZE_LLM": "1"}, True),
             ("unknown item", {"PLANT_L2R_HEAD": "mha,foo", "PLANT_L2R_FREEZE_LLM": "1"}, True),
             ("dropunseen without mha", {"PLANT_L2R_HEAD": "dropunseen", "PLANT_L2R_FREEZE_LLM": "1"}, True),
             ("mha=1 (no value allowed)", {"PLANT_L2R_HEAD": "mha=1", "PLANT_L2R_FREEZE_LLM": "1"}, True),
             ("PLANT_L2R_TRUNK without PLANT_L2R_FREEZE_LLM", {"PLANT_L2R_TRUNK": "/x"}, True),
             ("mha,dropunseen,lsub=4", {"PLANT_L2R_HEAD": "mha,dropunseen,lsub=4", "PLANT_L2R_FREEZE_LLM": "1"}, False)]
    for name, env, should in cases:
        for k in ("PLANT_L2R_HEAD", "PLANT_L2R_FREEZE_LLM", "PLANT_L2R_TRUNK"):
            os.environ.pop(k, None)
        os.environ.update(env)
        try:
            r = l2r._l2r_head_variant(); raised = False
        except ValueError:
            r = None; raised = True
        out[name] = {"ok": raised == should, "parsed": r}
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "rejmc":   # PLANT_BASE_HEAD planted / pscale and PLANT_LORA_TRAIN validation
    cases = [("PLANT_BASE_HEAD", "planted", True), ("PLANT_BASE_HEAD", "pscale=ladder", True),
             ("PLANT_BASE_HEAD", "planted,pscale=foo", True), ("PLANT_BASE_HEAD", "planted,pscale=flat,dot", True),
             ("PLANT_BASE_HEAD", "planted,pscale=flat,mask", True), ("PLANT_BASE_HEAD", "planted,pscale=ladder,bias", True),
             ("PLANT_HEAD", "pscale=ladder", True), ("PLANT_HEAD", "planted", True),
             ("PLANT_BASE_HEAD", "planted,pscale=ladder", False), ("PLANT_BASE_HEAD", "pscale=flat,planted", False)]
    for var, val, should in cases:
        os.environ[var] = val
        try:
            r = mc._head_variant(var); raised = False
        except ValueError:
            r = None; raised = True
        os.environ.pop(var)
        out[f"{var}={val}"] = {"ok": raised == should, "parsed": r}
    for val, should in (("q,x", True), ("q,v", False), ("", False)):
        os.environ["PLANT_LORA_TRAIN"] = val
        try:
            r = sorted(mc._lora_train_variant()); raised = False
        except ValueError:
            r = None; raised = True
        out[f"PLANT_LORA_TRAIN={val}"] = {"ok": raised == should, "parsed": r}
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "mk":   # Stage 4 (planted MHA) on the fake trunk -> planted_head.pt files for the Stage 5 children
    m = make_s4(); m.eval()
    with torch.no_grad():
        r = m(input_ids=ids, attention_mask=am)
    hl = r["head_logits"]                                                                   # (B, H, T, L)
    out["shape"] = list(hl.shape); out["no_loss_without_lookup"] = "loss" not in r
    A4 = torch.softmax(hl.masked_fill(~am.bool()[:, None, :, None], float("-inf")), dim=2).permute(0, 1, 3, 2)   # (B, H, L, T)
    keep_l = torch.ones(L, dtype=torch.bool); keep_l[2] = False
    sigma = planted_head_stds(hl, am)[:, :, keep_l].permute(1, 0, 2).reshape(H, -1).median(1).values
    torch.save({"A4": A4, "hl": hl, "sigma": sigma}, os.path.join(TMPD, "s4_out.pt"))
    torch.save(planted_head_state(m, CLASSES, [], [1.0] * H, {"test": 1}), os.path.join(TMPD, "planted_flat.pt"))
    torch.save(planted_head_state(m, CLASSES, [2], sigma.tolist(), {"test": 1}), os.path.join(TMPD, "planted.pt"))
    out["sigma"] = sigma.tolist()
    out["sigma_full"] = planted_head_stds(hl, am).permute(1, 0, 2).reshape(H, -1).median(1).values.tolist()
    try:
        planted_head_state(m, CLASSES[:-1], [], [1.0] * H, {}); out["state_rejects_bad_classes"] = False
    except ValueError:
        out["state_rejects_bad_classes"] = True
    print("JSON" + json.dumps(out)); sys.exit(0)

def mha_ref(m, h):
    q = m.label_embeddings.weight[None].expand(B, -1, -1)
    mo, _ = m.attention(q, h, h, key_padding_mask=(am == 0))
    return mc.readout(m.boost_add, mo, m.boost_mul, m.pooling, m.classifier)

if which == "base5":   # the baseline (no switch), same seed, for the Stage 5 comparisons
    torch.manual_seed(1)
    m = mc.define_model(FakeLLM(), L); m.eval()
    torch.save({k: v.detach().clone() for k, v in m.state_dict().items()}, os.path.join(TMPD, "base5.pt"))
    with torch.no_grad():
        r = m(input_ids=ids, attention_mask=am)
        out["logits"] = r["logits"].tolist(); out["ref"] = mha_ref(m, m.base_model(ids, am).hidden_states[-1]).tolist()
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "s5":   # Stage 5 = the baseline started from planted_head.pt (PLANT_BASE_HEAD=planted,pscale=$PS)
    P = torch.load(os.environ["PLANT_PLANTED"], weights_only=False)
    S4 = torch.load(os.path.join(TMPD, "s4_out.pt"))
    torch.manual_seed(1)
    m = mc.define_model(FakeLLM(), L); m.eval()
    att = m.attention
    W, bb = att.in_proj_weight.detach(), att.in_proj_bias.detach()
    c, s = mc.planted_scales(P["sigma_h"], os.environ["PS"]); cf = c.float()
    e = P["e"].clone(); e[P["excluded"]] = 0.0
    out["s_h"] = s.tolist()
    out["emb_eq"] = bool(torch.equal(m.label_embeddings.weight.detach(), e))
    out["excluded"] = P["excluded"]
    out["excluded_rows_zero"] = all(float(m.label_embeddings.weight[i].abs().sum()) == 0.0 for i in P["excluded"])
    out["wq_eq"] = bool(torch.equal(W[:D], (P["W_q"].view(H, DH, D) * cf[:, None, None]).view(D, D)))
    out["wk_eq"] = bool(torch.equal(W[D:2 * D], P["W_k"]))
    out["bq_eq"] = bool(torch.equal(bb[:D], (P["b_q"].view(H, DH) * cf[:, None]).view(D)))
    out["bk_eq"] = bool(torch.equal(bb[D:2 * D], P["b_k"]))
    base = torch.load(os.path.join(TMPD, "base5.pt"))
    sd = m.state_dict()
    out["same_keys"] = sorted(sd) == sorted(base)
    out["differ"] = sorted(k for k in base if not torch.equal(sd[k], base[k]))
    out["wv_same"] = bool(torch.equal(W[2 * D:], base["attention.in_proj_weight"][2 * D:]))
    out["bv_same"] = bool(torch.equal(bb[2 * D:], base["attention.in_proj_bias"][2 * D:]))
    out["wqk_differ"] = (not torch.equal(W[:D], base["attention.in_proj_weight"][:D])) and (not torch.equal(W[D:2 * D], base["attention.in_proj_weight"][D:2 * D]))
    with torch.no_grad():
        h = m.base_model(ids, am).hidden_states[-1]
        q = F.linear(m.label_embeddings.weight, W[:D], bb[:D]).view(L, H, DH).transpose(0, 1)          # (H, L, dh)
        k = F.linear(h, W[D:2 * D], bb[D:2 * D]).view(B, T, H, DH).transpose(1, 2)                     # (B, H, T, dh)
        lg = torch.matmul(k, q.transpose(1, 2)[None]) / math.sqrt(DH)                                   # (B, H, T, L)
        keep_l = torch.ones(L, dtype=torch.bool); keep_l[P["excluded"]] = False
        out["std_h"] = planted_head_stds(lg, am)[:, :, keep_l].permute(1, 0, 2).reshape(H, -1).median(1).values.tolist()
        qq = m.label_embeddings.weight[:, None, :].expand(L, B, D); hh = h.transpose(0, 1)
        _, wts = F.multi_head_attention_forward(qq, hh, hh, D, H, att.in_proj_weight, att.in_proj_bias, None, None, False,
                                                0.0, att.out_proj.weight, att.out_proj.bias, training=False,
                                                key_padding_mask=(am == 0), need_weights=True, average_attn_weights=False)
        # Stage 4's per-head softmax at Stage 5's scale: softmax(c_h * logit4) (labels whose e was kept)
        A = torch.softmax((S4["hl"] * cf[None, :, None, None]).masked_fill(~am.bool()[:, None, :, None], float("-inf")), dim=2)
        A = A.permute(0, 1, 3, 2)
        out["w_vs_s4"] = float((wts - A)[:, :, keep_l].abs().max()); out["w_shape"] = list(wts.shape)
        out["w_pad_mass"] = float(wts[1, :, :, 8:].sum())
        r = m(input_ids=ids, attention_mask=am)
        out["logits"] = r["logits"].tolist(); out["ref"] = mha_ref(m, h).tolist()
    # 6: mismatches
    try:
        mc.define_model(FakeLLM(), L + 1); out["nlabels_raises"] = False
    except ValueError:
        out["nlabels_raises"] = True
    pth = os.environ["PLANT_PLANTED"]
    out["classes_ok"] = mc.check_planted_classes(pth, CLASSES, CLASSES) is not None
    for name, cl, part in (("swapped", CLASSES[1:2] + CLASSES[:1] + CLASSES[2:], None), ("short", CLASSES[:-1], None),
                           ("partition", CLASSES, CLASSES[::-1])):
        try:
            mc.check_planted_classes(pth, cl, part); out[f"classes_{name}_raises"] = False
        except ValueError:
            out[f"classes_{name}_raises"] = True
    os.environ["PLANT_PLANTED"] = os.path.join(TMPD, "nonexistent.pt")
    try:
        mc.define_model(FakeLLM(), L); out["missing_file_raises"] = False
    except ValueError:
        out["missing_file_raises"] = True
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "loss":   # 2, 3, 4 on the planted MHA of Stage 4
    m = make_s4(lsub=2, chunk=16)                        # 16 // 8 = 2 labels per checkpointed chunk: 3 chunks
    out["bk_requires_grad"] = bool(m.l2r_bk.requires_grad)
    out["trainable"] = sorted(n for n, p in m.named_parameters() if p.requires_grad and not n.startswith("ground_model."))
    with torch.no_grad():
        m.l2r_label_on[L - 1] = False                   # one left-out label (dropunseen)
    on = m.l2r_label_on.tolist()
    m.eval()
    with torch.no_grad():   # grades rise with head 0's logit for (token, label): head 0 looks planted, the others do not
        allids = torch.arange(V)[None]
        z = m(input_ids=allids, attention_mask=torch.ones_like(allids))["head_logits"][0, 0]           # (V, L)
        m.lookup_table = torch.round(10 * torch.sigmoid((z - z.mean(0)) / z.std(0)))
        r = m(input_ids=ids, attention_mask=am)
    hl, gr = r["head_logits"], r["labels"]
    out["loss"] = float(r["loss"]); out["ref_loss"], out["rows"] = hand_loss(hl, list(range(L)), m.lookup_table, on)
    out["label_ids_eval"] = r["label_ids"].tolist()
    out["mean_logits"] = bool(torch.allclose(r["logits"], hl.mean(1)))
    last = am.sum(1) - 1
    out["special_pad_grades"] = float(gr[:, 0].abs().sum() + gr[torch.arange(B), last].abs().sum() + gr[1, 8:].abs().sum())
    out["left_out_grades"] = float(gr[:, :, L - 1].abs().sum()); out["real_grades"] = float(gr.sum())
    out["pad_logits"] = bool((hl[1, :, 8:, :] == -1e4).all())
    m.ground_model.pad_noise = 100.0
    with torch.no_grad():
        torch.manual_seed(9)
        r2 = m(input_ids=ids, attention_mask=am)
    m.ground_model.pad_noise = 0.0
    out["pad_hidden_changed"] = float((r2["hidden_states"] - r["hidden_states"]).abs().max())
    out["pad_loss_diff"] = abs(float(r2["loss"]) - float(r["loss"]))
    m_neg = copy.deepcopy(m)
    with torch.no_grad():
        m_neg.l2r_wq[:DH] *= -1; m_neg.l2r_bq[:DH] *= -1
        r3 = m_neg(input_ids=ids, attention_mask=am)
    real = am.bool()
    out["neg_head0_exact"] = bool(torch.equal(r3["head_logits"][:, 0].permute(0, 2, 1)[real.unsqueeze(1).expand(-1, L, -1)],
                                              -hl[:, 0].permute(0, 2, 1)[real.unsqueeze(1).expand(-1, L, -1)]))
    out["neg_others_same"] = bool(torch.equal(r3["head_logits"][:, 1:], hl[:, 1:]))
    out["loss_neg"] = float(r3["loss"])
    m.train(); m.l2r_bk.requires_grad_(True)
    torch.manual_seed(5)
    r4 = m(input_ids=ids, attention_mask=am)
    r4["loss"].backward()
    lab = r4["label_ids"].tolist()
    out["sub_labels"] = lab; out["sub_shape"] = list(r4["head_logits"].shape)
    out["loss_train"] = float(r4["loss"]); out["ref_loss_train"], _ = hand_loss(r4["head_logits"].detach(), lab, m.lookup_table, on)
    out["grad_max"] = {n: float(p.grad.abs().max()) for n, p in (("l2r_bk", m.l2r_bk), ("l2r_bq", m.l2r_bq),
                                                                 ("l2r_wq", m.l2r_wq), ("l2r_wk", m.l2r_wk))}
    eg = m.label_embeddings.weight.grad.abs().sum(1)
    out["e_grad_rows"] = [i for i in range(L) if float(eg[i]) > 0]
    print("JSON" + json.dumps(out)); sys.exit(0)

def tiny_mistral(seed=0):
    from transformers import MistralConfig, MistralForCausalLM
    cfg = MistralConfig(vocab_size=V, hidden_size=D, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16, max_position_embeddings=64)
    torch.manual_seed(seed)
    base = MistralForCausalLM(cfg).eval()
    base.config._name_or_path = base.name_or_path = "fake/tiny-mistral"   # PEFT records model.name_or_path
    return base

if which == "r1":   # rule R1: Stage 1 LoRA copied into Stage 4's q/k/v/o LoRA = PeftModel.from_pretrained(base, s1)
    from peft import LoraConfig, PeftModel, get_peft_model
    base = tiny_mistral()
    def stage1(r=16, targets=("q_proj", "v_proj"), name="fake/tiny-mistral", tag="s1"):
        b_ = copy.deepcopy(base); b_.config._name_or_path = b_.name_or_path = name
        s1 = get_peft_model(b_, LoraConfig(r=r, lora_alpha=32, target_modules=list(targets), lora_dropout=0.05, bias="none",
                                           task_type="CAUSAL_LM"))
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for n, p in s1.named_parameters():
                if "lora_" in n:
                    p.copy_(0.2 * torch.randn(p.shape, generator=g))
        d_ = os.path.join(TMPD, tag); s1.save_pretrained(d_)
        return d_
    def stage4(bf16, targets=("q_proj", "k_proj", "v_proj", "o_proj")):   # as learning2rank.load_base_model_and_tokenizer
        m4 = get_peft_model(copy.deepcopy(base), LoraConfig(r=16, lora_alpha=32, target_modules=list(targets),
                                                            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
        return m4.to(torch.bfloat16) if bf16 else m4
    s1 = stage1()
    x = torch.randint(0, V, (2, 10), generator=torch.Generator().manual_seed(2)); msk = torch.ones(2, 10, dtype=torch.long); msk[1, 7:] = 0
    for name, bf16 in (("fp32", False), ("bf16", True)):
        m4 = stage4(bf16)
        out[f"{name}_n"] = l2r.load_stage1_lora(m4, s1, "fake/tiny-mistral")
        m4.eval()
        b_ = copy.deepcopy(base)
        ref = PeftModel.from_pretrained(b_.to(torch.bfloat16) if bf16 else b_, s1).eval()
        with torch.no_grad():
            h4 = m4(input_ids=x, attention_mask=msk, output_hidden_states=True).hidden_states[-1]
            hr = ref(input_ids=x, attention_mask=msk, output_hidden_states=True).hidden_states[-1]
            h0 = stage4(bf16).eval()(input_ids=x, attention_mask=msk, output_hidden_states=True).hidden_states[-1]
        out[f"{name}_maxdiff"] = float((h4.float() - hr.float()).abs().max())
        out[f"{name}_vs_raw"] = float((h4.float() - h0.float()).abs().max())
        out[f"{name}_ko_B_zero"] = all(float(p.abs().max()) == 0.0 for n, p in m4.named_parameters()
                                       if ("k_proj" in n or "o_proj" in n) and "lora_B" in n)
        out[f"{name}_qv_dtypes"] = sorted({str(p.dtype) for n, p in m4.named_parameters() if ("q_proj" in n or "v_proj" in n) and "lora_" in n})
        out[f"{name}_inv_freq_dtype"] = str(m4.base_model.model.model.rotary_emb.inv_freq.dtype)
    bad = {"r=8": (stage1(r=8, tag="s1r8"), stage4(False)), "other base model": (stage1(name="fake/other", tag="s1base"), stage4(False)),
           "gate_proj (no Stage 4 LoRA there)": (stage1(targets=("q_proj", "gate_proj"), tag="s1gate"), stage4(False)),
           "Stage 4 without v_proj LoRA": (s1, stage4(False, targets=("q_proj", "k_proj", "o_proj")))}
    for name, (d_, m4) in bad.items():
        try:
            l2r.load_stage1_lora(m4, d_, "fake/tiny-mistral"); out[f"rejects {name}"] = False
        except ValueError:
            out[f"rejects {name}"] = True
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "lora":   # PLANT_LORA_TRAIN: Stage 2's head on a PEFT trunk, and the PLANT path (LTRModel ground model)
    from peft import LoraConfig, get_peft_model
    def peft4():
        p4 = get_peft_model(tiny_mistral(), LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                                      lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
        g = torch.Generator().manual_seed(4)
        with torch.no_grad():   # q/v LoRA non-zero (a Stage 1 trunk); k/o keep B = 0 (a frozen Stage 4)
            for n, p in p4.named_parameters():
                if "lora_B" in n and ("q_proj" in n or "v_proj" in n):
                    p.copy_(0.1 * torch.randn(p.shape, generator=g))
        return p4
    proj = lambda n: n.split(".lora_")[0].split(".")[-1]
    x = ids % V
    torch.manual_seed(1)
    m2 = mc.define_model(peft4(), L)
    out["stage2_kept"] = mc.apply_lora_train(m2)
    out["stage2_train"] = sorted({proj(n) for n, p in m2.named_parameters() if "lora_" in n and p.requires_grad})
    out["stage2_frozen"] = sorted({proj(n) for n, p in m2.named_parameters() if "lora_" in n and not p.requires_grad})
    out["stage2_head_trainable"] = all(p.requires_grad for n, p in m2.named_parameters() if not n.startswith("base_model."))
    torch.manual_seed(1)
    lt = LTRModel(LTRConfig(num_labels=L, hidden_size=D)); lt.ground_model = peft4()
    m5 = mc.define_model(lt, L)
    out["plant_class"] = type(m5).__name__
    mc.apply_lora_train(m5)
    out["plant_train"] = sorted({proj(n) for n, p in m5.named_parameters() if "lora_" in n and p.requires_grad})
    r = m5(input_ids=x, attention_mask=am, labels=y); r["loss"].backward()
    out["plant_grad"] = sorted({proj(n) for n, p in m5.named_parameters() if "lora_" in n and p.grad is not None and float(p.grad.abs().sum()) > 0})
    out["plant_queries_grad"] = m5.base_model.label_embeddings.weight.grad is not None
    print("JSON" + json.dumps(out)); sys.exit(0)

if which == "w":   # learning2rank's wave-2 helpers: setup, head metric, sigma + planted_head.pt, Stage 4's reload path
    import pandas as pd
    from datasets import Dataset
    from transformers import MistralConfig
    from torchmetrics.functional import retrieval_normalized_dcg
    fb = FakeLLM(); fb.config = MistralConfig(hidden_size=D, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
                                              intermediate_size=128, vocab_size=V)
    lookup = torch.randint(0, 11, (V, L), generator=torch.Generator().manual_seed(3)).float()
    torch.manual_seed(1)
    m = l2r.define_model(fb, L, lookup, plant_head=l2r.PLANT_L2R_HEAD)
    out["config"] = {k: v for k, v in m.config.to_dict().items() if k.startswith("plant_l2r")}
    out["params"] = sorted(n for n, _ in m.named_parameters() if not n.startswith("ground_model."))
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        m.label_embeddings.weight.copy_(torch.randn(L, D, generator=g)); m.l2r_bq.copy_(0.5 * torch.randn(D, generator=g))
    df_lbs = pd.DataFrame({"lbl": [3, 1, 0, 2, 5, 4], "lbl_val": ["c3", "c1", "c0", "c2", "c5", "c4"]})
    df_data = pd.DataFrame({"text": ["t"] * 4, "labels": ["c0;c1", "c2", "c1;c3", "c4"], "is_valid": [False, False, True, True]})
    scored = torch.zeros(L, 3, 4); scored[:, :, 1] = torch.arange(L, dtype=torch.float)[:, None]
    classes, never, excl = l2r.setup_planted_mha(m, df_data, df_lbs, scored, True)
    out["classes"] = classes; out["never"] = never; out["excluded"] = excl; out["label_on"] = m.l2r_label_on.tolist()
    bad = scored.clone(); bad[0, :, 1] = 1; bad[1, :, 1] = 0
    try:
        l2r.setup_planted_mha(m, df_data, df_lbs, bad, True); out["setup_rejects_order"] = False
    except ValueError:
        out["setup_rejects_order"] = True
    m.eval()
    with torch.no_grad():
        r = m(input_ids=ids, attention_mask=am)
    hn = l2r.head_ndcg_at_k(r["head_logits"], r["labels"])
    ref = {}
    for h in range(H):   # compute_metrics' recipe: sigmoid of numpy logits, rows with a positive grade, top 25 (= T here)
        p = torch.sigmoid(torch.tensor(r["head_logits"][:, h].numpy(), dtype=torch.float32)).permute(0, 2, 1).reshape(-1, T)
        yy = torch.tensor(r["labels"].numpy(), dtype=torch.float32).permute(0, 2, 1).reshape(-1, T)
        nz = yy.sum(1) > 0
        ref[f"ndcg@{min(25, T)}_h{h}"] = float(retrieval_normalized_dcg(p[nz], yy[nz], top_k=min(25, T)))
    out["head_ndcg"] = hn; out["head_ndcg_ref"] = ref
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as ex:
        tok = None; out["tokenizer_skip"] = repr(ex)[:200]
    N = 3
    if tok is not None:
        rows = [{"input_ids": ids[i % B], "attention_mask": am[i % B], "text": "x", "labels": "c0"} for i in range(5)]
        ds = Dataset.from_list(rows); ds.set_format("torch", columns=["input_ids", "attention_mask", "text", "labels"])
        trainer = types.SimpleNamespace(model=m, args=types.SimpleNamespace(per_device_eval_batch_size=2),
                                        state=types.SimpleNamespace(best_model_checkpoint="ck-1", best_metric=0.5))
        path = l2r.write_planted_head(trainer, ds, tok, TMPD, classes, never, excl, "fake/model")
        P = torch.load(path, weights_only=False)
        ii = torch.stack([ids[i % B] for i in range(N)]); aa = torch.stack([am[i % B] for i in range(N)])
        with torch.no_grad():
            hl3 = m(input_ids=ii, attention_mask=aa)["head_logits"]
        on = m.l2r_label_on
        sig = planted_head_stds(hl3, aa)[:, :, on].permute(1, 0, 2).reshape(H, -1).median(1).values
        out["sigma_file"] = P["sigma_h"]; out["sigma_ref"] = sig.tolist()
        out["file_e_eq"] = bool(torch.equal(P["e"], m.label_embeddings.weight.detach()))
        out["file_w_eq"] = all(bool(torch.equal(P[k], getattr(m, a).detach())) for k, a in
                               (("W_q", "l2r_wq"), ("b_q", "l2r_bq"), ("W_k", "l2r_wk"), ("b_k", "l2r_bk")))
        out["file_meta"] = {k: P[k] for k in ("classes", "excluded")}; out["file_config"] = P["config"]
        out["lookup_back"] = m.lookup_table is lookup
    d4 = os.path.join(TMPD, "s4dir"); os.makedirs(d4, exist_ok=True)
    torch.save(m.state_dict(), os.path.join(d4, "pytorch_model.bin")); m.config.save_pretrained(d4)
    def fake_base(name, *a, **k):
        fb2 = FakeLLM(); fb2.config = fb.config; return fb2, None
    l2r.load_base_model_and_tokenizer = fake_base
    l2r.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: "tok")
    m2, _ = l2r.load_custom_task_model_and_tokenizer(d4, "x", True, False, device="cpu", lookup_table=lookup, skip_push_to_hub=True)
    out["reload_head"] = m2.plant_l2r_head
    out["reload_same"] = all(bool(torch.equal(m2.state_dict()[k], v)) for k, v in m.state_dict().items())
    m2.eval()
    with torch.no_grad():
        out["reload_logits_eq"] = bool(torch.equal(m2(input_ids=ids, attention_mask=am)["head_logits"], r["head_logits"]))
    print("JSON" + json.dumps(out)); sys.exit(0)
raise SystemExit(f"unknown WHICH {which}")
'''

TMPD = tempfile.mkdtemp(prefix="test_planted_mha_")


def run(which, **env):
    e = dict(os.environ, WHICH=which, TMPD=TMPD)
    for k in ("PLANT_HEAD", "PLANT_BASE_HEAD", "PLANT_OPT", "PLANT_FIX", "PLANT_SCORER", "PLANT_SKIP_TEST", "PLANT_PLANTED",
              "PLANT_LORA_TRAIN", "PLANT_L2R_HEAD", "PLANT_L2R_FREEZE_LLM", "PLANT_L2R_TRUNK", "PS"):
        e.pop(k, None)
    e.update(env)
    p = subprocess.run([sys.executable, "-c", CHILD], env=e, capture_output=True, text=True, cwd=SCRIPTS)
    line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
    if not line:
        print(p.stdout[-3000:], p.stderr[-4000:])
        raise SystemExit(f"child failed: {which} {env}")
    return json.loads(line[0][4:])


def close(a, b, tol=1e-5):
    import numpy as np
    return bool(np.allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=1e-5))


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


def checks_planted_mha():
    """Groups 0-7, R1 and PLANT_LORA_TRAIN."""
    # ---- 0: unset = as run
    u = run("unset")
    check("unset: LTRModel has only label_embeddings (no planted-MHA parameter or buffer)",
          [n for n in u["params"] if not n.startswith("ground_model.")] == ["label_embeddings.weight"] and u["buffers"] == [])
    check("unset: label_embeddings is the as-run draw (nn.Embedding + trunc_normal_ std 0.01 right after the seed)", u["init_same_draw"])
    check("unset: logits = bmm(h, E^T), the as-run dot product", u["logits_eq"] and u["keys"] == ["hidden_states", "labels", "logits", "loss"])
    check("unset: loss = chunked_approxNDCG_loss as run", abs(u["loss"] - u["ref_loss"]) < 1e-6)
    check("unset: PLANT_L2R_HEAD empty, notail off", u["l2r_head"] == {} and u["notail"] is False)
    check("unset: learning2rank.define_model adds no plant_l2r_* key and no planted parameter",
          u["define_model_keys"] == [] and u["define_model_params"] == ["label_embeddings.weight"])
    f0 = run("fix")
    check("Stage 4 chunker as run: 505 tokens -> 2 chunks (overlap-only tail), 510 -> 2, 1015 -> 3",
          f0["chunks_505"] == [507, 7] and f0["chunks_510"] == [512, 12] and f0["chunks_1015"] == [512, 512, 17] and not f0["notail"])
    fi = run("fix", PLANT_FIX="idcg")
    check("Stage 4 chunker with PLANT_FIX=idcg (as the stored frozen Stage 4 ran) = as run", fi == f0)
    fn = run("fix", PLANT_FIX="idcg,notail")
    check("Stage 4 chunker with notail: 505 and 510 tokens -> one chunk; 1015 keeps its third window",
          fn["chunks_505"] == [507] and fn["chunks_510"] == [512] and fn["chunks_1015"] == [512, 512, 17] and fn["notail"])
    rl = run("rejl2r")
    for name, v in rl.items():
        check(f"PLANT_L2R_HEAD/TRUNK validation: {name} -> {'parsed ' + json.dumps(v['parsed']) if v['parsed'] else 'rejected'}", v["ok"])
    check("PLANT_L2R_HEAD=mha,dropunseen,lsub=4 parses with sigma_n default 512",
          rl["mha,dropunseen,lsub=4"]["parsed"] == {"mha": True, "dropunseen": True, "lsub": 4, "sigma_n": 512})
    rm = run("rejmc")
    for name, v in rm.items():
        check(f"switch validation: {name} -> {'parsed ' + json.dumps(v['parsed']) if v['parsed'] is not None else 'rejected'}", v["ok"])

    # ---- Stage 4 -> planted_head.pt -> Stage 5
    mk = run("mk")
    check("Stage 4 planted MHA: head logits (b, H, T, n); no loss without a lookup table", mk["shape"] == [2, 8, 12, 6] and mk["no_loss_without_lookup"])
    check("planted_head_state rejects a classes list of the wrong length", mk["state_rejects_bad_classes"])
    b5 = run("base5")
    check("7 (unset): the baseline's logits = nn.MultiheadAttention + readout reference", close(b5["logits"], b5["ref"], 1e-5))
    sf = run("s5", PLANT_BASE_HEAD="planted,pscale=flat", PLANT_PLANTED=os.path.join(TMPD, "planted_flat.pt"), PS="flat")
    check("1: softmax over real tokens of Stage 4's per-head logits = F.multi_head_attention_forward per-head weights (c_h = 1)",
          sf["w_vs_s4"] < 1e-6 and sf["w_shape"] == [2, 8, 6, 12] and sf["w_pad_mass"] == 0.0)
    check("7: planted (flat) forward = nn.MultiheadAttention + readout reference", close(sf["logits"], sf["ref"], 1e-5))
    sl = run("s5", PLANT_BASE_HEAD="planted,pscale=ladder", PLANT_PLANTED=os.path.join(TMPD, "planted.pt"), PS="ladder")
    check("5: label_embeddings = e, with the left-out label's row 0", sl["emb_eq"] and sl["excluded"] == [2] and sl["excluded_rows_zero"])
    check("5: in_proj_weight[:d] = c_h W_q per head, [d:2d] = W_k; in_proj_bias[:d] = c_h b_q, [d:2d] = b_k",
          sl["wq_eq"] and sl["wk_eq"] and sl["bq_eq"] and sl["bk_eq"])
    check("5: only label_embeddings, in_proj_weight[:2d] and in_proj_bias[:d] differ from the baseline (same seed, no switch): "
          "W_v, b_v, out_proj, boost, pooling, classifier and the trunk are identical",
          sl["same_keys"] and sl["differ"] == ["attention.in_proj_bias", "attention.in_proj_weight", "label_embeddings.weight"]
          and sl["wv_same"] and sl["bv_same"] and sl["wqk_differ"])
    check(f"5: per-head logit std on the measurement batch = s_h = 2^(3-h) (rel 1e-3): {[round(x, 4) for x in sl['std_h']]}",
          sl["s_h"] == [8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625]
          and all(abs(a - b) <= 1e-3 * b for a, b in zip(sl["std_h"], sl["s_h"])))
    check("5 (flat, file sigma_h = 1, so c_h = 1): Stage 5's per-head logit std = Stage 4's own on the same batch",
          sf["s_h"] == [1.0] * 8 and close(sf["std_h"], mk["sigma_full"], 1e-5))
    check("1 (ladder): per-head weights = softmax(c_h x Stage 4's logits) for the labels whose e was kept", sl["w_vs_s4"] < 1e-5)
    check("7: planted (ladder) forward = nn.MultiheadAttention + readout reference", close(sl["logits"], sl["ref"], 1e-5))
    check("6: num_labels mismatch raises", sl["nlabels_raises"] and sf["nlabels_raises"])
    check("6: classes check: equal passes; swapped / short / partition mismatch raise",
          sl["classes_ok"] and sl["classes_swapped_raises"] and sl["classes_short_raises"] and sl["classes_partition_raises"])
    check("6: missing PLANT_PLANTED file raises", sl["missing_file_raises"])

    # ---- 2, 3, 4: the planting loss
    ls = run("loss")
    check("4: b_k is not trainable; trainable = e, W_q, W_k, b_q",
          ls["bk_requires_grad"] is False and ls["trainable"] == ["l2r_bq", "l2r_wk", "l2r_wq", "label_embeddings.weight"])
    check(f"3: loss = mean over (chunk, label, head) of the hand-written approxNDCG ({ls['rows']} rows; ideal DCG; rows without a "
          f"positive grade and the left-out label excluded)", abs(ls["loss"] - ls["ref_loss"]) < 1e-5 and ls["rows"] > 0)
    check("3: evaluation scores every label; logits = the head mean", ls["label_ids_eval"] == list(range(6)) and ls["mean_logits"])
    check("2: padding, position 0 and the last real token carry grade 0; the left-out label has no grade; padding logits -1e4",
          ls["special_pad_grades"] == 0.0 and ls["left_out_grades"] == 0.0 and ls["real_grades"] > 0 and ls["pad_logits"])
    check("2: changing the hidden states at padding (by up to ~400) leaves the loss unchanged",
          ls["pad_hidden_changed"] > 10 and ls["pad_loss_diff"] == 0.0)
    check(f"3: negating head 0's logits (W_q rows, b_q of head 0) raises the loss ({ls['loss']:.4f} -> {ls['loss_neg']:.4f}); "
          f"the other heads are unchanged", ls["neg_head0_exact"] and ls["neg_others_same"] and ls["loss_neg"] > ls["loss"] + 1e-3)
    check(f"3: training ranks ceil(5/2) = 3 of the 5 planted labels, the same subset for every head ({ls['sub_labels']})",
          len(ls["sub_labels"]) == 3 and len(set(ls["sub_labels"])) == 3 and 5 not in ls["sub_labels"]
          and ls["sub_shape"] == [2, 8, 12, 3])
    check("3: the training loss = the hand-written loss over that subset", abs(ls["loss_train"] - ls["ref_loss_train"]) < 1e-5)
    check("3: gradient reaches e (only the subset's rows), W_q, W_k and b_q",
          ls["e_grad_rows"] == ls["sub_labels"] and all(ls["grad_max"][k] > 1e-6 for k in ("l2r_bq", "l2r_wq", "l2r_wk")))
    check(f"4: b_k's gradient is zero (max {ls['grad_max']['l2r_bk']:.2e} vs W_k's {ls['grad_max']['l2r_wk']:.2e})",
          ls["grad_max"]["l2r_bk"] <= 1e-5 * ls["grad_max"]["l2r_wk"])

    # ---- R1
    r1 = run("r1")
    for nm in ("fp32", "bf16"):
        check(f"R1 ({nm}): Stage 4 hidden states with the copied Stage 1 LoRA = PeftModel.from_pretrained(base, stage1) "
              f"(max diff {r1[nm + '_maxdiff']:.1e}; 2 layers x q,v x A,B = {r1[nm + '_n']} tensors)",
              r1[nm + "_maxdiff"] == 0.0 and r1[nm + "_n"] == 8 and r1[nm + "_vs_raw"] > 1e-3)
        check(f"R1 ({nm}): k/o LoRA keep B = 0; the copied q/v LoRA keeps the adapter's float32", r1[nm + "_ko_B_zero"] and r1[nm + "_qv_dtypes"] == ["torch.float32"])
    print(f"INFO R1: Stage 4's PEFT model cast to bfloat16 has rotary inv_freq {r1['bf16_inv_freq_dtype']} (float32 build: {r1['fp32_inv_freq_dtype']})")
    for k in [k for k in r1 if k.startswith("rejects ")]:
        check(f"R1: load_stage1_lora {k}", r1[k])

    # ---- PLANT_LORA_TRAIN
    lo = run("lora", PLANT_LORA_TRAIN="q,v")
    check("PLANT_LORA_TRAIN=q,v (Stage 2 head): only q_proj/v_proj LoRA train, k/o frozen, the head trains",
          lo["stage2_train"] == ["q_proj", "v_proj"] and lo["stage2_frozen"] == ["k_proj", "o_proj"] and lo["stage2_head_trainable"])
    check("PLANT_LORA_TRAIN=q,v (PLANT path, LTRModel ground model): only q/v LoRA train and get gradient; the planted queries train",
          lo["plant_class"] == "MultilabelICDPlantClassifier" and lo["plant_train"] == ["q_proj", "v_proj"]
          and lo["plant_grad"] == ["q_proj", "v_proj"] and lo["plant_queries_grad"])
    l0 = run("lora")
    check("PLANT_LORA_TRAIN unset: no-op, every LoRA tensor trains (as run)",
          l0["stage2_kept"] is None and l0["stage2_train"] == ["k_proj", "o_proj", "q_proj", "v_proj"] and l0["stage2_frozen"] == []
          and l0["plant_train"] == ["k_proj", "o_proj", "q_proj", "v_proj"])


def checks_stage4_helpers():
    """learning2rank helpers, planted_head.pt and the reload. Returns why write_planted_head was skipped, or None."""
    skipped = None
    # ---- learning2rank helpers, planted_head.pt, reload
    w = run("w", PLANT_L2R_HEAD="mha,dropunseen,sigma_n=3", PLANT_L2R_FREEZE_LLM="1")
    check("define_model(plant_head): config plant_l2r_head=mha, 8 heads, lsub 8; planted parameters built",
          w["config"] == {"plant_l2r_head": "mha", "plant_l2r_heads": 8, "plant_l2r_lsub": 8}
          and w["params"] == ["l2r_bk", "l2r_bq", "l2r_wk", "l2r_wq", "label_embeddings.weight"])
    check("setup_planted_mha: classes in lbl order; labels without a training document left out (dropunseen)",
          w["classes"] == ["c0", "c1", "c2", "c3", "c4", "c5"] and w["never"] == [3, 4, 5] and w["excluded"] == [3, 4, 5]
          and w["label_on"] == [True, True, True, False, False, False] and w["setup_rejects_order"])
    check("head_ndcg_at_k = compute_metrics' ndcg@k recipe per head", close([w["head_ndcg"][k] for k in sorted(w["head_ndcg"])],
                                                                          [w["head_ndcg_ref"][k] for k in sorted(w["head_ndcg_ref"])], 1e-6))
    if "tokenizer_skip" in w:
        skipped = ("write_planted_head's two checks need the Qwen/Qwen3-8B tokenizer from the Hugging Face Hub, which "
                   "is not in the repository (HF_HUB_OFFLINE=0 to fetch it)")
        print(f"SKIP write_planted_head (no tokenizer offline: {w['tokenizer_skip']})")
    else:
        check("write_planted_head: sigma_h = per-head median std over the first sigma_n chunks x planted labels", close(w["sigma_file"], w["sigma_ref"], 1e-6))
        check("write_planted_head: e, W_q, b_q, W_k, b_k, classes and excluded as in the model; lookup table restored",
              w["file_e_eq"] and w["file_w_eq"] and w["file_meta"] == {"classes": w["classes"], "excluded": [3, 4, 5]} and w["lookup_back"]
              and w["file_config"]["num_heads"] == 8 and w["file_config"]["best_metric"] == 0.5)
    check("Stage 4's reload (load_custom_task_model_and_tokenizer) rebuilds the planted head from its config, same tensors and logits",
          w["reload_head"] == "mha" and w["reload_same"] and w["reload_logits_eq"])
    return skipped


def main():
    _reset()
    checks_planted_mha()
    checks_stage4_helpers()
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


def test_planted_mha():
    _reset()
    checks_planted_mha()
    assert ok, "failed checks:\n" + "\n".join(FAILED)


def test_planted_mha_stage4_helpers():
    _reset()
    skipped = checks_stage4_helpers()
    assert ok, "failed checks:\n" + "\n".join(FAILED)
    if skipped:
        pytest.skip(skipped + " (the other checks of this test passed)")


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
