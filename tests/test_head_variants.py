"""CPU test of the PLANT_HEAD / PLANT_BASE_HEAD switches in multilabel_classify.define_model (redesign screening).

    pytest tests/test_head_variants.py          (or, without pytest: python tests/test_head_variants.py)

With a tiny fake base model it checks, for each variant:
  - unset variables give exactly the original heads (same parameters, same logits as a hand-written reference);
  - PLANT_HEAD=mha starts exactly at PLANT (zero-initialised output projection), and gradients reach the branch;
  - PLANT_HEAD=mask puts no attention on padding; temp=X divides the scores by X;
  - PLANT_BASE_HEAD=dot is PLANT's head on the baseline's queries (no nn.MultiheadAttention parameters);
  - 2026-11-30 arms: PLANT_HEAD temp8p (d; a temperature per label by training band) and qnorm (e; A1, the planted
    query scale normalised per label from PLANT_QSCALE), main()'s partition and scale-file checks, and the rejected
    combinations;
  - with REF_SCRIPTS=<a copy of the as-run scripts/>: unset and the earlier switches give bit-for-bit the outputs of the
    as-run code (same logits, references, gradients and parameter names).
Each variant runs in a fresh interpreter, because the switches are read when the module is imported.
"""
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow   # about 50 fresh interpreters: several minutes on a laptop

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")

CHILD = r'''
import json, os, sys, types
import torch, torch.nn as nn
sys.argv = ["x"]
import multilabel_classify as mc

torch.manual_seed(0)
B, T, D, L = 2, 12, 64, 5
class FakeLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=D, model_type="qwen3", _name_or_path="fake")
        self.model = types.SimpleNamespace(model=types.SimpleNamespace(name_or_path="fake"))
        self.lin = nn.Linear(D, D)
    def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
        h = self.lin(torch.nn.functional.one_hot(input_ids % D, D).float())
        return types.SimpleNamespace(hidden_states=[h, h])
class FakeLTR(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=D, model_type="ltr_model", _name_or_path="fake")
        self.lin = nn.Linear(D, D)
        self.label_embeddings = nn.Embedding(L, D)
    def forward(self, input_ids, attention_mask=None, output_hidden_states=True, candidate_label_ids=None, candidate_mask=None):
        h = self.lin(torch.nn.functional.one_hot(input_ids % D, D).float())
        return {"hidden_states": h, "logits": h @ self.label_embeddings.weight.T}
ids = torch.randint(0, 1000, (B, T)); am = torch.ones(B, T, dtype=torch.long); am[1, 8:] = 0
y = torch.zeros(B, L); y[0, 1] = 1; y[1, 3] = 1
out = {"mc_file": os.path.abspath(mc.__file__)}
which = os.environ["WHICH"]
if which == "bpb":   # PLANT_BASE_HEAD=bias: baseline + frozen planted scorer
    class FakeScorer(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.lin = nn.Linear(D, D); self.label_embeddings = nn.Embedding(L, D); self.num_labels = L; self.lookup_table = None
        def forward(self, input_ids, attention_mask=None, **kw):
            h = self.lin(torch.nn.functional.one_hot(input_ids % D, D).float())
            return {"hidden_states": h, "logits": h @ self.label_embeddings.weight.T}
    holder = {}
    class FakeLTRClass:
        @staticmethod
        def from_pretrained(path, **kw):
            holder["s"] = FakeScorer().float(); return holder["s"]   # built under bf16 default dtype, as Stage 5 does; CPU test has no autocast
    mc.LTRModel = FakeLTRClass
    torch.manual_seed(1)
    m = mc.define_model(FakeLLM(), L)
    sc = holder["s"]
    m.eval()   # no training forwards counted until the annealing check below
    out["scorer_in_params"] = any(p is q for p in m.parameters() for q in sc.parameters())
    out["scorer_in_state_dict"] = any(k.startswith("_pb_scorer") or "lin.weight" == k for k in m.state_dict())
    with torch.no_grad():
        m.pb_beta.zero_()
        r0 = m(input_ids=ids, attention_mask=am)
        h = m.base_model(ids, am).hidden_states[-1]
        q = m.label_embeddings.weight[None].expand(B, -1, -1)
        mo, _ = m.attention(q, h, h, key_padding_mask=(am == 0))
        out["bpb_beta0"] = r0["logits"].tolist()
        out["ref_beta0"] = mc.readout(m.boost_add, mo, m.boost_mul, m.pooling, m.classifier).tolist()
        m.pb_beta.copy_(torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]))
        r1 = m(input_ids=ids, attention_mask=am)
        h4 = sc(ids, am)["hidden_states"]
        s_hat = torch.einsum("btd,nd->bnt", h4, sc.label_embeddings.weight) / m.pb_sigma
        last = am.sum(1) - 1
        for b in range(B):
            s_hat[b, :, 0] = -4.0; s_hat[b, :, last[b]] = -4.0
        Wq, Wk, Wv = m.attention.in_proj_weight.chunk(3); bq, bk, bv = m.attention.in_proj_bias.chunk(3)
        Qh = (m.label_embeddings.weight @ Wq.T + bq).view(L, 8, -1)
        Kh = (h @ Wk.T + bk).view(B, T, 8, -1); Vh = (h @ Wv.T + bv).view(B, T, 8, -1)
        outs = torch.zeros(B, L, D)
        for b in range(B):
            heads = []
            for hh in range(8):
                lg = Qh[:, hh] @ Kh[b, :, hh].T / (D // 8) ** 0.5 + m.pb_beta[hh] * s_hat[b]
                lg[:, am[b] == 0] = -1e4
                heads.append(torch.softmax(lg, -1) @ Vh[b, :, hh])
            outs[b] = m.attention.out_proj(torch.cat(heads, -1))
        out["bpb_ladder"] = r1["logits"].tolist()
        out["ref_ladder"] = mc.readout(m.boost_add, outs, m.boost_mul, m.pooling, m.classifier).tolist()
    r2 = m(input_ids=ids, attention_mask=am, labels=y); r2["loss"].backward()
    out["beta_grad"] = float(m.pb_beta.grad.abs().sum())
    out["scorer_grad"] = any(p.grad is not None for p in sc.parameters())
    if m.pb_anneal > 0:   # annealing: after N training forwards the head equals the plain baseline head
        m.train()
        with torch.no_grad():
            for _ in range(int(m.pb_anneal) + 2):
                m(input_ids=ids, attention_mask=am)
            m.eval()
            out["annealed_logits"] = m(input_ids=ids, attention_mask=am)["logits"].tolist()
            out["forwards"] = int(m.pb_forwards)
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "pmh":   # PLANT_BASE_HEAD=plantmh: planted multi-head attention, no random queries
    class FakeScorer(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.lin = nn.Linear(D, D); self.label_embeddings = nn.Embedding(L, D); self.num_labels = L; self.lookup_table = None
        def forward(self, input_ids, attention_mask=None, **kw):
            h = self.lin(torch.nn.functional.one_hot(input_ids % D, D).float())
            return {"hidden_states": h, "logits": h @ self.label_embeddings.weight.T}
    holder = {}
    class FakeLTRClass:
        @staticmethod
        def from_pretrained(path, **kw):
            holder["s"] = FakeScorer().float(); return holder["s"]
    mc.LTRModel = FakeLTRClass
    torch.manual_seed(1)
    m = mc.define_model(FakeLLM(), L); m.eval(); sc = holder["s"]
    out["params"] = sorted(n for n, p in m.named_parameters() if p.requires_grad)
    with torch.no_grad():
        r1 = m(input_ids=ids, attention_mask=am)
        h = m.base_model(ids, am).hidden_states[-1]
        h4 = sc(ids, am)["hidden_states"]
        sp = torch.einsum("btd,nd->bnt", h4, sc.label_embeddings.weight)
        last = am.sum(1) - 1
        taus = [9.0 * 2.0 ** (k - 3) for k in range(8)]
        V = m.pm_v(h).view(B, T, 8, -1)
        outs = torch.zeros(B, L, D)
        for b in range(B):
            keep = am[b].bool().clone(); keep[0] = False; keep[last[b]] = False
            heads = [torch.softmax(sp[b][:, keep] / taus[k], -1) @ V[b][keep][:, k] for k in range(8)]
            outs[b] = m.pm_o(torch.cat(heads, -1))
        out["pmh"] = r1["logits"].tolist()
        out["ref_pmh"] = mc.readout(m.boost_add, outs, m.boost_mul, m.pooling, m.classifier).tolist()
    r2 = m(input_ids=ids, attention_mask=am, labels=y); r2["loss"].backward()
    out["grad_v"] = float(m.pm_v.weight.grad.abs().sum()); out["grad_o"] = float(m.pm_o.weight.grad.abs().sum())
    out["label_emb_grad"] = m.label_embeddings.weight.grad is not None
    out["scorer_grad"] = any(p.grad is not None for p in sc.parameters())
    out["q_grad"] = float(m.pm_queries.grad.abs().sum()) if getattr(m, "pm_queries", None) is not None else None
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "pres":   # PLANT_BASE_HEAD=plantres: baseline + zero-initialised planted residual branch
    class FakeScorer(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.lin = nn.Linear(D, D); self.label_embeddings = nn.Embedding(L, D); self.num_labels = L; self.lookup_table = None
        def forward(self, input_ids, attention_mask=None, **kw):
            h = self.lin(torch.nn.functional.one_hot(input_ids % D, D).float())
            return {"hidden_states": h, "logits": h @ self.label_embeddings.weight.T}
    holder = {}
    class FakeLTRClass:
        @staticmethod
        def from_pretrained(path, **kw):
            holder["s"] = FakeScorer().float(); return holder["s"]
    mc.LTRModel = FakeLTRClass
    torch.manual_seed(1)
    m = mc.define_model(FakeLLM(), L); m.eval(); sc = holder["s"]
    with torch.no_grad():
        r0 = m(input_ids=ids, attention_mask=am)
        h = m.base_model(ids, am).hidden_states[-1]
        q = m.label_embeddings.weight[None].expand(B, -1, -1)
        mo, _ = m.attention(q, h, h, key_padding_mask=(am == 0))
        out["pres_init"] = r0["logits"].tolist()
        out["ref_base"] = mc.readout(m.boost_add, mo, m.boost_mul, m.pooling, m.classifier).tolist()
        torch.manual_seed(3); m.pr_proj.weight.normal_(0, 0.05); m.pr_proj.bias.normal_(0, 0.05)
        r1 = m(input_ids=ids, attention_mask=am)
        h4 = sc(ids, am)["hidden_states"]
        sp = torch.einsum("btd,nd->bnt", h4, sc.label_embeddings.weight)
        last = am.sum(1) - 1
        outs = torch.zeros(B, L, D)
        for b in range(B):
            keep = am[b].bool().clone(); keep[0] = False; keep[last[b]] = False
            a = torch.softmax(sp[b][:, keep], -1)                         # (L, kept)
            outs[b] = mo[b] + m.pr_proj(a @ h[b][keep])
        out["pres_active"] = r1["logits"].tolist()
        out["ref_active"] = mc.readout(m.boost_add, outs, m.boost_mul, m.pooling, m.classifier).tolist()
    with torch.no_grad():
        m.pr_proj.weight.zero_(); m.pr_proj.bias.zero_()
    r2 = m(input_ids=ids, attention_mask=am, labels=y); r2["loss"].backward()
    out["proj_grad"] = float(m.pr_proj.weight.grad.abs().sum())
    out["scorer_grad"] = any(p.grad is not None for p in sc.parameters())
    out["beta_trainable"] = bool(m.pb_beta.requires_grad)
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "pb":
    torch.manual_seed(1)
    m = mc.define_model(FakeLTR(), L)
    out["planted_q_requires_grad"] = bool(m.base_model.label_embeddings.weight.requires_grad)
    # beta = 0: must equal nn.MultiheadAttention (same parameters) with padding masked
    with torch.no_grad():
        m.pb_beta.zero_()
        r0 = m(input_ids=ids, attention_mask=am)
        o = m.base_model(ids, am); h = o["hidden_states"]
        q = m.pb_queries.weight[None].expand(B, -1, -1)
        mo, _ = m.pb_mha(q, h, h, key_padding_mask=(am == 0))
        out["pb_beta0"] = r0["logits"].tolist()
        out["ref_beta0"] = mc.readout(m.boost_add, mo, m.boost_mul, m.pooling, m.classifier).tolist()
    # beta = ladder: hand-written reference with the bias
    with torch.no_grad():
        m.pb_beta.copy_(torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]))
        r1 = m(input_ids=ids, attention_mask=am)
        s_hat = torch.einsum("btd,nd->bnt", h, m.base_model.label_embeddings.weight) / m.pb_sigma
        last = am.sum(1) - 1
        for b in range(B):
            s_hat[b, :, 0] = -4.0; s_hat[b, :, last[b]] = -4.0
        Wq, Wk, Wv = m.pb_mha.in_proj_weight.chunk(3); bq, bk, bv = m.pb_mha.in_proj_bias.chunk(3)
        Qh = (m.pb_queries.weight @ Wq.T + bq).view(L, 8, -1)
        Kh = (h @ Wk.T + bk).view(B, T, 8, -1); Vh = (h @ Wv.T + bv).view(B, T, 8, -1)
        outs = torch.zeros(B, L, D)
        for b in range(B):
            heads = []
            for hh in range(8):
                lg = Qh[:, hh] @ Kh[b, :, hh].T / (D // 8) ** 0.5 + m.pb_beta[hh] * s_hat[b]
                lg[:, am[b] == 0] = -1e4
                heads.append(torch.softmax(lg, -1) @ Vh[b, :, hh])
            outs[b] = m.pb_mha.out_proj(torch.cat(heads, -1))
        out["pb_ladder"] = r1["logits"].tolist()
        out["ref_ladder"] = mc.readout(m.boost_add, outs, m.boost_mul, m.pooling, m.classifier).tolist()
    r2 = m(input_ids=ids, attention_mask=am, labels=y)
    r2["loss"].backward()
    out["beta_grad"] = float(m.pb_beta.grad.abs().sum())
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "fix":
    from ptranking.ltr_adhoc.eval.eval_utils import LABEL_TYPE
    from ptranking.metric.adhoc_metric import torch_dcg_at_k
    from ptranking.ltr_adhoc.listwise.approxNDCG import get_approx_ranks
    preds = torch.randn(3, 7); stds = torch.zeros(3, 7); stds[0, [5, 6]] = 1; stds[1, 0] = 1; stds[2, [2, 4, 6]] = 1
    out["loss"] = float(mc.ranking_loss(preds, stds, LABEL_TYPE.MultiLabel, False))
    pis = get_approx_ranks(preds, alpha=10, gpu=False)
    dcg = ((2 ** stds - 1) / torch.log2(pis + 1)).sum(1)
    ideal = torch.sort(stds, 1, descending=True).values
    idcg = ((2 ** ideal - 1) / torch.log2(torch.arange(7).float() + 2)).sum(1)
    out["ref_ideal"] = float(-(dcg / idcg).mean())
    unsorted_idcg = ((2 ** stds - 1) / torch.log2(torch.arange(7).float() + 2)).sum(1)
    out["ref_as_run"] = float(-(dcg / unsorted_idcg).mean())
    # logits dtype under bf16 autocast (CPU)
    torch.manual_seed(1)
    m = mc.define_model(FakeLTR(), L)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r = m(input_ids=ids, attention_mask=am, labels=y)
    out["logits_dtype"] = str(r["logits"].dtype)
    # chunk_text on a 505-token text: as run 2 chunks (the second holds only the last 5 tokens), notail 1
    class Tok:
        cls_token_id = None; bos_token_id = None; pad_token_id = 7; sep_token_id = None; eos_token_id = 8
        model_input_names = ["input_ids", "attention_mask"]
        def __call__(self, text, add_special_tokens=False, return_tensors="pt", return_attention_mask=True):
            n = int(text)
            return {"input_ids": torch.arange(100, 100 + n)[None], "attention_mask": torch.ones(1, n, dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=True):
            return "x"
    for n_tok in (505, 510, 1015):
        ch = mc.chunk_text(str(n_tok), False, [1, 0], Tok(), max_length=512, overlap=10)
        out[f"chunks_{n_tok}"] = [int(c["attention_mask"].sum()) for c in ch]
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "opt":
    torch.manual_seed(1)
    m = mc.define_model(FakeLTR(), L)
    m.base_model.extra = nn.Module(); m.base_model.extra.lora_A = nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    m.pr_proj = nn.Linear(4, 4)
    m.base_model.label_embeddings.weight.data = m.base_model.label_embeddings.weight.data.bfloat16()
    targs = types.SimpleNamespace(per_device_train_batch_size=8, gradient_accumulation_steps=4, num_train_epochs=9, max_steps=-1)
    optim, sched = mc.get_optimizer_and_scheduler(m, list(range(320)), targs, initial_lr=3e-5, final_lr=1e-6, warmup_steps=5)
    g = optim.param_groups
    names = {id(p): n for n, p in m.named_parameters()}
    out["groups"] = [{"lr": gg["initial_lr"], "eps": gg["eps"], "names": sorted(names[id(p)] for p in gg["params"])} for gg in g]
    out["dtypes_after"] = sorted({str(p.dtype) for p in m.parameters() if p.requires_grad})
    for _ in range(80):
        optim.step(); sched.step()
    out["lr_end"] = [gg["lr"] for gg in optim.param_groups]
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "pnew":   # PLANT_HEAD nospec / vo / ladder (wave 1, 2026-11-29)
    am2 = am.clone()
    if os.environ.get("EMPTY") == "1":
        am2[1, 2:] = 0                         # document 1: only the two special tokens
    torch.manual_seed(1)
    m = mc.define_model(FakeLTR(), L); m.eval()
    if os.environ.get("PERTURB") == "1" and m.pv_v is not None:
        with torch.no_grad():
            torch.manual_seed(3)
            for p in (m.pv_v.weight, m.pv_v.bias, m.pv_o.weight, m.pv_o.bias):
                p.add_(0.05 * torch.randn_like(p))
    out["params"] = sorted(n for n, p in m.named_parameters() if p.requires_grad)
    if m.pv_v is not None:
        out["wv_absmax"] = float(m.pv_v.weight.abs().max()); out["bias_abs"] = float(m.pv_v.bias.abs().sum() + m.pv_o.bias.abs().sum())
    with torch.no_grad():
        r = m(input_ids=ids, attention_mask=am2)
        h = m.base_model(ids, am2)["hidden_states"].float()
        s = torch.einsum("btd,nd->bnt", h, m.base_model.label_embeddings.weight.float())
        keep = am2.bool().clone(); keep[:, 0] = False; keep[torch.arange(B), am2.sum(1) - 1] = False
        keep[:, 0] = keep[:, 0] | ~keep.any(1)
        taus = m.pv_tau.tolist(); Hh = len(taus)
        V = m.pv_v(h) if m.pv_v is not None else h
        outs = torch.zeros(B, L, D)
        for b in range(B):
            heads = [torch.softmax(s[b][:, keep[b]] / t, -1) @ V[b][keep[b]][:, k * D // Hh:(k + 1) * D // Hh]
                     for k, t in enumerate(taus)]
            cat = torch.cat(heads, -1)
            outs[b] = m.pv_o(cat) if m.pv_o is not None else cat
        out["logits"] = r["logits"].tolist()
        out["ref"] = mc.readout(m.boost_add, outs, m.boost_mul, m.pooling, m.classifier).tolist()
        out["excluded_mass"] = float(sum(r["attn_weights"][b][:, ~keep[b]].sum() for b in range(B)))
        out["finite"] = bool(torch.isfinite(r["logits"]).all()); out["taus"] = taus
    r2 = m(input_ids=ids, attention_mask=am2, labels=y); r2["loss"].backward()
    out["grad"] = {n: float(p.grad.abs().sum()) if p.grad is not None else None for n, p in m.named_parameters()}
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "t8p":   # PLANT_HEAD temp8p (2026-11-30 arm d): one temperature per label by training band
    part = json.loads(os.environ["PART"]) if os.environ.get("PART") else None
    torch.manual_seed(1)
    m = mc.define_model(FakeLTR(), L, label_partition=part); m.eval()
    bufs = dict(m.named_buffers())
    out["buffers"] = sorted(bufs); out["state_keys"] = sorted(m.state_dict())
    out["tau_l"] = bufs["pv_tau_l"].tolist() if "pv_tau_l" in bufs else None
    out["pv_tau"] = bufs["pv_tau"].tolist() if "pv_tau" in bufs else None
    with torch.no_grad():
        r = m(input_ids=ids, attention_mask=am)
        h = m.base_model(ids, am)["hidden_states"].float()
        s = torch.einsum("btd,nd->bnt", h, m.base_model.label_embeddings.weight.float())
        keep = am.bool().clone(); keep[:, 0] = False; keep[torch.arange(B), am.sum(1) - 1] = False
        tl = json.loads(os.environ.get("TAU_REF", "null"))          # the temperatures written by hand, one per label
        if tl is not None:
            outs = torch.zeros(B, L, D)
            for b in range(B):
                for l in range(L):
                    outs[b, l] = torch.softmax(s[b, l][keep[b]] / tl[l], -1) @ h[b][keep[b]]
            out["ref"] = mc.readout(m.boost_add, outs, m.boost_mul, m.pooling, m.classifier).tolist()
        out["logits"] = r["logits"].tolist()
        out["excluded_mass"] = float(sum(r["attn_weights"][b][:, ~keep[b]].sum() for b in range(B)))
    r2 = m(input_ids=ids, attention_mask=am, labels=y); r2["loss"].backward()
    out["grad"] = {n: float(p.grad.abs().sum()) if p.grad is not None else None for n, p in m.named_parameters()}
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "t8pfail":   # temp8p's build without a usable partition must raise (cases in CASES, built in one process)
    for name, part in json.loads(os.environ["CASES"]):
        torch.manual_seed(1)
        try:
            mc.define_model(FakeLTR(), L, label_partition=part); out[name] = "built"
        except ValueError as e:
            out[name] = "raised: " + str(e)
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "parse":   # the PLANT_HEAD parser (what the import runs) on each string of CASES, in one process
    for s_ in json.loads(os.environ["CASES"]):
        os.environ["PLANT_HEAD"] = s_
        try:
            out[s_] = {"ok": mc._head_variant("PLANT_HEAD")}
        except ValueError as e:
            out[s_] = {"raised": str(e)}
    os.environ.pop("PLANT_HEAD")
    print("JSON" + json.dumps(out)); sys.exit(0)
class FakeLTR16(FakeLTR):   # the planted queries in bfloat16, as Stage 5 holds them
    def forward(self, input_ids, attention_mask=None, output_hidden_states=True, candidate_label_ids=None, candidate_mask=None):
        h = self.lin(torch.nn.functional.one_hot(input_ids % D, D).float())
        return {"hidden_states": h, "logits": h @ self.label_embeddings.weight.float().T}
def fake_ltr16():
    torch.manual_seed(1)
    base = FakeLTR16()
    base.label_embeddings.weight.data = base.label_embeddings.weight.data.bfloat16()
    return base
if which == "qn":   # PLANT_HEAD qnorm (2026-11-30 arm e, A1): q_l <- f_l q_l at build
    base = fake_ltr16()
    W0 = base.label_embeddings.weight.detach().clone()
    torch.manual_seed(1)
    m = mc.define_model(base, L); m.eval()
    fh = json.loads(os.environ.get("F_HAND", "null"))
    if fh is not None:   # the by-hand model: built without qnorm, its queries then multiplied by f here
        Wp = m.base_model.label_embeddings.weight
        with torch.no_grad():
            Wp.data = (Wp.float() * torch.tensor(fh, dtype=torch.float32)[:, None]).to(Wp.dtype)
    W1 = m.base_model.label_embeddings.weight.detach()
    bufs = dict(m.named_buffers())
    out["buffers"] = sorted(bufs); out["dtype"] = str(W1.dtype); out["W_unchanged"] = bool(torch.equal(W1, W0))
    out["W1"] = W1.float().tolist()
    out["qscale"] = bufs["pv_qscale"].tolist() if "pv_qscale" in bufs else None
    if "pv_qscale" in bufs:
        f = bufs["pv_qscale"]
        out["rows_scaled"] = bool(torch.equal(W1, (W0.float() * f[:, None]).to(W0.dtype)))
        out["rows_equal"] = [bool(torch.equal(W1[l], W0[l])) for l in range(L)]
    out["config_qscale"] = m.config.__dict__.get("pv_qscale_file")
    with torch.no_grad():
        out["logits"] = m(input_ids=ids, attention_mask=am)["logits"].tolist()
    r2 = m(input_ids=ids, attention_mask=am, labels=y); r2["loss"].backward()
    g = m.base_model.label_embeddings.weight.grad
    out["q_grad_rows"] = [float(g[l].float().abs().sum()) for l in range(L)] if g is not None else None
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "qnfail":   # qnorm's build with each PLANT_QSCALE of CASES (None = unset) must raise, in one process
    for name, path in json.loads(os.environ["CASES"]):
        if path is None:
            os.environ.pop("PLANT_QSCALE", None)
        else:
            os.environ["PLANT_QSCALE"] = path
        try:
            mc.define_model(fake_ltr16(), L); out[name] = "built"
        except ValueError as e:
            out[name] = "raised: " + str(e)
    print("JSON" + json.dumps(out)); sys.exit(0)
if which == "mainchk":   # main()'s checks for temp8p / qnorm: load_run_partition, check_qscale_classes
    import tempfile
    def attempt(fn, *a):
        try:
            fn(*a); return "ok"
        except ValueError as e:
            return "raised: " + str(e)
    cls = json.loads(os.environ["PART"])["classes"]
    d = tempfile.mkdtemp()
    out["part_missing"] = attempt(mc.load_run_partition, d, cls)
    json.dump(json.loads(os.environ["PART"]), open(os.path.join(d, "labels_partition.json"), "w"))
    out["part_ok"] = attempt(mc.load_run_partition, d, cls)
    out["part_returned"] = mc.load_run_partition(d, cls) == json.loads(os.environ["PART"])
    out["part_order"] = attempt(mc.load_run_partition, d, cls[::-1])
    out["part_short"] = attempt(mc.load_run_partition, d, cls[:-1])
    qs = os.environ["QSC"]                                       # seen = all but the last label
    out["q_ok"] = attempt(mc.check_qscale_classes, qs, cls, [len(cls) - 1])
    out["q_order"] = attempt(mc.check_qscale_classes, qs, cls[::-1], [0])
    out["q_seen"] = attempt(mc.check_qscale_classes, qs, cls, [0])
    out["q_missing"] = attempt(mc.check_qscale_classes, "/nonexistent/qscale.pt", cls, [len(cls) - 1])
    print("JSON" + json.dumps(out)); sys.exit(0)
torch.manual_seed(1)
m = mc.define_model(FakeLTR() if which == "plant" else FakeLLM(), L)
torch.manual_seed(2)
r = m(input_ids=ids, attention_mask=am, labels=y)
out["logits"] = r["logits"].tolist()
out["params"] = sorted(n for n, _ in m.named_parameters())
aw = r["attn_weights"]
out["pad_mass_doc1"] = float(aw[1, :, 8:].sum()) if aw is not None and aw.dim() == 3 and aw.size(-1) == T else None
r["loss"].backward()
out["grad"] = {n: float(p.grad.abs().sum()) if p.grad is not None else None for n, p in m.named_parameters()}
# hand-written reference of the ORIGINAL plant head (softmax over all positions, no scaling, raw values)
if which == "plant":
    with torch.no_grad():
        o = m.base_model(ids, am)
        a = torch.softmax(o["logits"], dim=1).transpose(1, 2)
        ao = torch.bmm(a, o["hidden_states"])
        lg = m.classifier(m.pooling(torch.addcmul(m.boost_add, ao, m.boost_mul))).squeeze(-1)
        out["ref_original_plant"] = lg.tolist()
        s = o["logits"] / 3.0
        s = s.masked_fill((am == 0)[:, :, None], torch.finfo(s.dtype).min)
        a = torch.softmax(s, dim=1).transpose(1, 2)
        ao = torch.bmm(a, o["hidden_states"])
        out["ref_mask_temp3"] = m.classifier(m.pooling(torch.addcmul(m.boost_add, ao, m.boost_mul))).squeeze(-1).tolist()
        a = torch.softmax(o["logits"], dim=1).transpose(1, 2)
        mh = (o["hidden_states"] * am[:, :, None]).sum(1) / am.sum(1, keepdim=True)
        ao = torch.bmm(a, o["hidden_states"]) + mh[:, None, :]
        out["ref_mean"] = m.classifier(m.pooling(torch.addcmul(m.boost_add, ao, m.boost_mul))).squeeze(-1).tolist()
else:
    with torch.no_grad():
        h = m.base_model(ids, am).hidden_states[-1]
        q = m.label_embeddings.weight[None].expand(B, -1, -1)
        s = torch.bmm(h, q.transpose(1, 2))
        a = torch.softmax(s, dim=1).transpose(1, 2)
        ao = torch.bmm(a, h)
        out["ref_dot"] = m.classifier(m.pooling(torch.addcmul(m.boost_add, ao, m.boost_mul))).squeeze(-1).tolist()
        mh = (h * am[:, :, None]).sum(1) / am.sum(1, keepdim=True)
        ao = mh[:, None, :].expand(-1, L, -1)
        out["ref_mean"] = m.classifier(m.pooling(torch.addcmul(m.boost_add, ao, m.boost_mul))).squeeze(-1).tolist()
print("JSON" + json.dumps(out))
'''


LAST = {}   # stdout and stderr of the last child


def child(which, cwd=None, **env):
    """One fresh interpreter running CHILD; cwd (default: scripts/) decides which multilabel_classify it imports."""
    e = dict(os.environ, WHICH=which)
    for k in ("PLANT_HEAD", "PLANT_BASE_HEAD", "PLANT_OPT", "PLANT_FIX", "PLANT_SCORER", "PERTURB", "EMPTY", "PLANT_QSCALE",
              "PART", "TAU_REF", "F_HAND", "CASES", "QSC"):
        e.pop(k, None)
    e.setdefault("OMP_NUM_THREADS", "1")   # the same thread count in every child, so exact comparisons across children hold
    e.setdefault("MKL_NUM_THREADS", "1")
    e.update(env)
    p = subprocess.run([sys.executable, "-c", CHILD], env=e, capture_output=True, text=True, cwd=cwd or SCRIPTS)
    LAST.update(stdout=p.stdout, stderr=p.stderr)
    line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
    return (json.loads(line[0][4:]) if line else None), p


def run(which, cwd=None, **env):
    out, p = child(which, cwd=cwd, **env)
    if out is None:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f"child failed: {which} {env}")
    return out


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


def main():
    """Every check of this file, in order; True when all pass."""
    global ok
    ok = True
    FAILED.clear()
    p0 = run("plant")
    check("PLANT unset: logits = hand-written original head", close(p0["logits"], p0["ref_original_plant"]))
    check("PLANT unset: no mha parameters", not any("mha" in n for n in p0["params"]))
    check("PLANT unset: padding gets attention (original behaviour)", p0["pad_mass_doc1"] > 0.01)
    pm = run("plant", PLANT_HEAD="mha")
    check("PLANT mha: starts exactly at PLANT (same logits as unset)", close(pm["logits"], p0["logits"]))
    check("PLANT mha: has the branch's parameters", any(n.startswith("mha.") for n in pm["params"]) and "mha_queries.weight" in pm["params"])
    check("PLANT mha: gradient reaches the zero-init output projection", (pm["grad"].get("mha.out_proj.weight") or 0) > 0)
    pt = run("plant", PLANT_HEAD="mask,temp=3")
    check("PLANT mask,temp=3: logits = hand-written reference", close(pt["logits"], pt["ref_mask_temp3"]))
    check("PLANT mask: no attention on padding", pt["pad_mass_doc1"] < 1e-6)
    b0 = run("base")
    check("BASE unset: has nn.MultiheadAttention", any(n.startswith("attention.") for n in b0["params"]))
    bd = run("base", PLANT_BASE_HEAD="dot")
    check("BASE dot: no nn.MultiheadAttention parameters", not any(n.startswith("attention.") for n in bd["params"]))
    check("BASE dot: logits = PLANT's head on the baseline queries", close(bd["logits"], bd["ref_dot"]))
    check("BASE dot: padding gets attention (like PLANT)", bd["pad_mass_doc1"] > 0.01)
    bdm = run("base", PLANT_BASE_HEAD="dot,mask")
    check("BASE dot,mask: no attention on padding", bdm["pad_mass_doc1"] < 1e-6)
    check("BASE dot: gradient reaches the label queries", (bd["grad"].get("label_embeddings.weight") or 0) > 0)
    po = run("opt", PLANT_OPT="head_lr=1e-3,eps=1e-8,clip=0")
    check("OPT: two groups, LoRA at 3e-5 and head at 1e-3", len(po["groups"]) == 2 and abs(po["groups"][0]["lr"] - 3e-5) < 1e-12 and abs(po["groups"][1]["lr"] - 1e-3) < 1e-12)
    check("OPT: eps 1e-8 in both groups", all(abs(g["eps"] - 1e-8) < 1e-20 for g in po["groups"]))
    check("OPT: LoRA group holds only lora_ params", all("lora_" in n for n in po["groups"][0]["names"]) and len(po["groups"][0]["names"]) == 1)
    check("OPT: head group holds queries, boost and classifier", {"boost_mul", "boost_add", "classifier.weight", "base_model.label_embeddings.weight"} <= set(po["groups"][1]["names"]))
    check("OPT: both groups decay to the same fraction (1e-6/3e-5)", abs(po["lr_end"][1] / po["lr_end"][0] - 1e-3 / 3e-5) < 1e-6)
    pn = run("opt")
    check("OPT unset: one group at 3e-5, eps 1e-6 (the original optimiser)", len(pn["groups"]) == 1 and abs(pn["groups"][0]["lr"] - 3e-5) < 1e-12 and abs(pn["groups"][0]["eps"] - 1e-6) < 1e-15)
    ppr = run("opt", PLANT_OPT="eps=1e-8,clip=0,fp32=1,pr_lr=3e-4")
    check("OPT pr_lr: pr_proj in its own group at 3e-4, head at 3e-5", len(ppr["groups"]) == 3 and abs(ppr["groups"][2]["lr"] - 3e-4) < 1e-12
          and sorted(ppr["groups"][2]["names"]) == ["pr_proj.bias", "pr_proj.weight"] and abs(ppr["groups"][1]["lr"] - 3e-5) < 1e-12)
    pf32 = run("opt", PLANT_OPT="head_lr=1e-3,eps=1e-8,clip=0,fp32=1")
    check("OPT fp32=1: every trainable tensor is float32 before the optimiser", pf32["dtypes_after"] == ["torch.float32"])
    check("OPT without fp32: bf16 tensors stay bf16 (as run)", "torch.bfloat16" in po["dtypes_after"])
    fx0 = run("fix")
    check("FIX unset: loss = as-run normaliser (labels in index order)", abs(fx0["loss"] - fx0["ref_as_run"]) < 1e-5)
    check("FIX unset: logits stay bf16 under autocast (as run)", fx0["logits_dtype"] == "torch.bfloat16")
    check("FIX unset: 505-token text gives 2 chunks, the second with 5 real tokens + 2 specials", fx0["chunks_505"] == [507, 7] and fx0["chunks_510"] == [512, 12])
    fx = run("fix", PLANT_FIX="idcg,logits32,notail")
    check("FIX idcg: loss = ideal-DCG normaliser", abs(fx["loss"] - fx["ref_ideal"]) < 1e-5 and abs(fx["loss"] - fx["ref_as_run"]) > 1e-3)
    check("FIX logits32: logits float32 under bf16 autocast", fx["logits_dtype"] == "torch.float32")
    check("FIX notail: 505 and 510 tokens give one chunk", fx["chunks_505"] == [507] and fx["chunks_510"] == [512])
    check("FIX notail: 1015 tokens keep the third window (5 new tokens)", fx["chunks_1015"] == [512, 512, 17] and fx0["chunks_1015"] == [512, 512, 17])
    pb = run("pb", PLANT_HEAD="bias")
    check("PLANT-B: planted queries frozen", pb["planted_q_requires_grad"] is False)
    check("PLANT-B beta=0: equals nn.MultiheadAttention with padding masked (the baseline's head)", close(pb["pb_beta0"], pb["ref_beta0"], 1e-4))
    check("PLANT-B ladder: logits = hand-written attention with the planted bias", close(pb["pb_ladder"], pb["ref_ladder"], 1e-4))
    check("PLANT-B ladder differs from beta=0", not close(pb["pb_ladder"], pb["pb_beta0"]))
    check("PLANT-B: gradient reaches beta", pb["beta_grad"] > 0)
    pm = run("pmh", PLANT_BASE_HEAD="plantmh", PLANT_SCORER="/nonexistent/stage4")
    check("PLANT-MH: logits = hand-written planted multi-head attention (temperature ladder) + own V/O + readout", close(pm["pmh"], pm["ref_pmh"], 1e-4))
    check("PLANT-MH: no baseline attention and no trainable random label queries", not any(n.startswith("attention.") or n.startswith("label_embeddings") for n in pm["params"]))
    check("PLANT-MH: gradient reaches V and O, not the label queries or the scorer", pm["grad_v"] > 0 and pm["grad_o"] > 0 and not pm["label_emb_grad"] and not pm["scorer_grad"])
    pmq = run("pmh", PLANT_BASE_HEAD="plantmh,qtrain", PLANT_SCORER="/nonexistent/stage4")
    check("PLANT-MH qtrain: same logits at the start as with frozen queries", close(pmq["pmh"], pm["pmh"], 1e-5))
    check("PLANT-MH qtrain: gradient reaches the trainable planted queries, not the scorer", (pmq["q_grad"] or 0) > 0 and not pmq["scorer_grad"])
    check("PLANT-MH (frozen): no trainable query copy", pm["q_grad"] is None)
    pmt = run("pmh", PLANT_BASE_HEAD="plantmh,tau0=1.125", PLANT_SCORER="/nonexistent/stage4")
    check("PLANT-MH tau0=9/8 equals the default ladder", close(pmt["pmh"], pm["pmh"], 1e-6))
    pmw = run("pmh", PLANT_BASE_HEAD="plantmh,tau0=9", PLANT_SCORER="/nonexistent/stage4")
    check("PLANT-MH tau0=9 differs from the default ladder", not close(pmw["pmh"], pm["pmh"], 1e-6))
    pr = run("pres", PLANT_BASE_HEAD="plantres", PLANT_SCORER="/nonexistent/stage4")
    check("BASE plantres: at the start equals the plain baseline head", close(pr["pres_init"], pr["ref_base"], 1e-5))
    check("BASE plantres: with the branch on = baseline + map of the planted attention over the trunk's states", close(pr["pres_active"], pr["ref_active"], 1e-4))
    check("BASE plantres: gradient reaches the zero-initialised map, not the scorer; beta unused", pr["proj_grad"] > 0 and not pr["scorer_grad"] and not pr["beta_trainable"])
    bpa = run("bpb", PLANT_BASE_HEAD="bias,bias_anneal=3", PLANT_SCORER="/nonexistent/stage4")
    check("BASE bias_anneal: at the start equals the un-annealed ladder", close(bpa["bpb_ladder"], bpa["ref_ladder"], 1e-4))
    check("BASE bias_anneal: after N training forwards equals the plain baseline head", close(bpa["annealed_logits"], bpa["ref_beta0"], 1e-4) and bpa["forwards"] >= 3)
    bpb = run("bpb", PLANT_BASE_HEAD="bias", PLANT_SCORER="/nonexistent/stage4")
    check("BASE bias: scorer not among the classifier's parameters or state_dict", not bpb["scorer_in_params"] and not bpb["scorer_in_state_dict"])
    check("BASE bias beta=0: equals the plain baseline head (nn.MultiheadAttention, padding masked)", close(bpb["bpb_beta0"], bpb["ref_beta0"], 1e-4))
    check("BASE bias ladder: logits = hand-written attention with the frozen scorer's planted bias", close(bpb["bpb_ladder"], bpb["ref_ladder"], 1e-4))
    check("BASE bias: gradient reaches beta, not the scorer", bpb["beta_grad"] > 0 and not bpb["scorer_grad"])
    pmn = run("plant", PLANT_HEAD="mean")
    check("PLANT mean: logits = planted output + masked document mean", close(pmn["logits"], pmn["ref_mean"]))
    check("PLANT mean: differs from unset PLANT", not close(pmn["logits"], p0["logits"]))
    bmn = run("base", PLANT_BASE_HEAD="mean")
    check("BASE mean: no nn.MultiheadAttention parameters", not any(n.startswith("attention.") for n in bmn["params"]))
    check("BASE mean: logits = readout of the masked document mean", close(bmn["logits"], bmn["ref_mean"]))
    check("BASE mean: gradient reaches the readout (boost_mul)", (bmn["grad"].get("boost_mul") or 0) > 0)
    check("BASE unset: identical to before the switches (same as hand-check of params)", "attention.in_proj_weight" in b0["params"])
    # ---- wave 1 (2026-11-29, docs/design-paths/heads.md): nospec / vo / ladder; no random-query attention anywhere
    NOQ = lambda ps: not any(n.startswith(("mha", "pb_", "attention.")) for n in ps) and sum("label_embeddings" in n for n in ps) == 1
    GR = lambda r, ks: all((r["grad"].get(k) or 0) > 0 for k in ks)
    pnw = run("pnew", PLANT_HEAD="nospec,temp=3")
    check("nospec,temp=3: logits = reference (fp32 scores; padding, first and last real token excluded)", close(pnw["logits"], pnw["ref"]))
    check("nospec: no attention on padding, position 0 or the last real token", pnw["excluded_mass"] < 1e-6)
    check("nospec: gradient reaches the planted queries and the trunk", GR(pnw, ["base_model.label_embeddings.weight", "base_model.lin.weight"]))
    pe = run("pnew", PLANT_HEAD="nospec", EMPTY="1")
    check("nospec: a chunk with only special tokens falls back to position 0 (finite, = reference)", pe["finite"] and close(pe["logits"], pe["ref"]))
    pv = run("plant", PLANT_HEAD="vo")
    check("vo (identity): starts exactly at PLANT as run (softmax over all positions)", close(pv["logits"], p0["logits"]))
    check("vo: no random-query attention parameters; one label table (the planted queries)", NOQ(pv["params"]))
    check("vo: gradient reaches pv_v, pv_o, the planted queries and the trunk",
          GR(pv, ["pv_v.weight", "pv_o.weight", "base_model.label_embeddings.weight", "base_model.lin.weight"]))
    pb0 = run("pnew", PLANT_HEAD="vo,nospec,temp=3")
    check("vo,nospec,temp=3 (identity) = nospec,temp=3 at the start", close(pb0["logits"], pnw["logits"]))
    pbp = run("pnew", PLANT_HEAD="vo,nospec,temp=3", PERTURB="1")
    check("vo,nospec,temp=3 (V/O moved off identity): logits = W_o(attention @ W_v h) reference", close(pbp["logits"], pbp["ref"], 1e-4))
    check("vo,nospec,temp=3 moved off identity differs from identity", not close(pbp["logits"], pb0["logits"]))
    pl = run("pnew", PLANT_HEAD="ladder,tau0=0.5", PERTURB="1")
    check("ladder: temperatures 0.5 * 2^h, h = 0..7", close(pl["taus"], [0.5 * 2 ** k for k in range(8)]))
    check("ladder: logits = per-head reference", close(pl["logits"], pl["ref"], 1e-4))
    check("ladder: no random-query attention parameters", NOQ(pl["params"]))
    check("ladder: no attention on padding, position 0 or the last real token", pl["excluded_mass"] < 1e-6)
    check("ladder: gradient reaches pv_v, pv_o and the planted queries", GR(pl, ["pv_v.weight", "pv_o.weight", "base_model.label_embeddings.weight"]))
    pl1 = run("pnew", PLANT_HEAD="ladder,tau0=3,tau_ratio=1", PERTURB="1")
    check("ladder with all temperatures 3 = vo,nospec,temp=3 with the same V/O (head split and concat exact)", close(pl1["logits"], pbp["logits"], 1e-4))
    po_vo = run("opt", PLANT_OPT="eps=1e-8,clip=0,fp32=1", PLANT_HEAD="vo")
    check("OPT v2b + vo: pv_v/pv_o in the non-LoRA group at 3e-5; every trainable tensor float32",
          {"pv_v.weight", "pv_o.weight"} <= set(po_vo["groups"][1]["names"]) and abs(po_vo["groups"][1]["lr"] - 3e-5) < 1e-12
          and po_vo["dtypes_after"] == ["torch.float32"])
    pvm = run("pnew", PLANT_HEAD="vo,vomha,nospec,temp=3")
    check("vomha: W_v within nn.MultiheadAttention's slice bound sqrt(6/(4d)); V/O biases zero",
          pvm["wv_absmax"] <= (6 / (4 * 64)) ** 0.5 + 1e-7 and pvm["bias_abs"] == 0.0)
    for bad in ("ladder", "ladder,tau0=1,temp=2", "tau0=1", "vomha", "vo,mha", "nospec,bias", "ladder,tau0=1,mean"):
        try:
            run("pnew", PLANT_HEAD=bad); rejected = False
        except SystemExit:
            rejected = True
        check(f"PLANT_HEAD={bad!r} is rejected", rejected)

    # ---- 2026-11-30 dev arms (docs/design-paths/heads.md): (d) temp8p, (e) qnorm (A1, docs/design-paths/heads.md)
    import tempfile
    import torch   # only to write the toy PLANT_QSCALE files
    TMPQ = tempfile.mkdtemp(prefix="test_qnorm_")
    CLS = ["c0", "c1", "c2", "c3", "c4"]
    PART = {"classes": CLS, "rare": {"c0": 3, "c2": 0, "c4": 7}, "not_rare": {"c1": 8, "c3": 20}, "zero": {"c2": 0}}
    PJ = json.dumps(PART)
    SAME = lambda a, b: a["logits"] == b["logits"] and a["grad"] == b["grad"]   # exact
    t0 = run("t8p", PLANT_HEAD="nospec,temp=3")
    t0p = run("t8p", PLANT_HEAD="nospec,temp=3", PART=PJ)
    check("unset (temp8p, qnorm): nospec,temp=3 has its pv_tau buffer only (no pv_tau_l, no pv_qscale), and passing the "
          "partition changes nothing (identical logits and gradients)",
          t0["buffers"] == ["pv_tau"] and t0["tau_l"] is None and t0p["buffers"] == ["pv_tau"] and SAME(t0, t0p))
    check("unset: the t8p child's nospec,temp=3 = the pnew child's (identical logits)", t0["logits"] == pnw["logits"])
    t3 = run("t8p", PLANT_HEAD="nospec,temp=3,temp8p=3", PART=PJ)
    check("temp8p=3 with temp=3: tau_l = 3 for every label; logits and gradients identical to plain nospec,temp=3",
          t3["tau_l"] == [3.0] * 5 and SAME(t3, t0))
    t15 = run("t8p", PLANT_HEAD="nospec,temp=3,temp8p=1.5", PART=PJ, TAU_REF=json.dumps([3.0, 1.5, 3.0, 1.5, 3.0]))
    t15_out = LAST["stdout"]
    check("temp8p=1.5: tau_l = 1.5 for the partition's not_rare labels (c1, c3) and 3 for the others (rare c0, c4; zero c2); "
          "pv_tau stays [3]", t15["tau_l"] == [3.0, 1.5, 3.0, 1.5, 3.0] and t15["pv_tau"] == [3.0])
    check("temp8p=1.5: logits = hand-written reference (each label's float32 scores divided by its own tau in the masked softmax);"
          " differs from temp=3", close(t15["logits"], t15["ref"]) and not close(t15["logits"], t0["logits"]))
    check("temp8p: no attention on padding, position 0 or the last real token; gradient reaches the planted queries and the trunk",
          t15["excluded_mass"] < 1e-6 and GR(t15, ["base_model.label_embeddings.weight", "base_model.lin.weight"]))
    LINE8 = ("[head variant] temp8p: tau 1.5 for 2 labels (not_rare, train freq 8-20); tau 3 for 3 labels (2 rare with train "
             "freq 3-7, 1 zero)")
    check(f"temp8p: one [head variant] line with the label counts per temperature: {LINE8}",
          t15_out.count("[head variant] temp8p:") == 1 and LINE8 in t15_out)
    bad_parts = [["no partition", None], ["4 classes", dict(PART, classes=CLS[:4])],
                 ["not a split", dict(PART, rare={"c0": 3, "c2": 0})]]                     # c4 in neither list
    tf = run("t8pfail", PLANT_HEAD="nospec,temp=3,temp8p=2", CASES=json.dumps(bad_parts))
    check("temp8p fails loudly: no partition (the message names labels_partition.json), a partition of the wrong length, "
          "rare / not_rare not splitting the classes", all(tf[n].startswith("raised") for n, _ in bad_parts)
          and "labels_partition.json" in tf["no partition"])
    PH_OK = {"nospec,temp=4.5,temp8p=3.0": {"nospec": True, "temp": 4.5, "temp8p": 3.0},
             "nospec,temp=4.5,qnorm": {"nospec": True, "temp": 4.5, "qnorm": True},
             "nospec,qnorm": {"nospec": True, "qnorm": True}, "mask,nospec,temp=3,qnorm": {"mask": True, "nospec": True,
                                                                                           "temp": 3.0, "qnorm": True}}
    PH_BAD = {"nospec,temp=3,temp8p=2,mask": "temp8p excludes", "vo,nospec,temp=3,temp8p=2": "temp8p excludes",
              "vo,vomha,nospec,temp=3,temp8p=2": "temp8p excludes", "nospec,temp=3,temp8p=2,qnorm": "temp8p excludes",
              "ladder,tau0=1,temp8p=2": "temp8p only with nospec and temp",
              "ladder,tau0=1,nospec,temp=3,temp8p=2": "ladder needs tau0 and excludes temp",
              "temp=3,temp8p=2": "temp8p only with nospec and temp", "nospec,temp8p=2": "temp8p only with nospec and temp",
              "nospec,temp=3,temp8p": "temp8p needs a temperature", "nospec,temp=3,temp8p=0": "temp8p needs a temperature",
              "nospec,temp=3,temp8p=-1": "temp8p needs a temperature", "nospec,temp=3,temp8p=nan": "temp8p needs a temperature",
              "qnorm": "qnorm only with nospec", "temp=3,qnorm": "qnorm only with nospec",
              "ladder,tau0=1,qnorm": "qnorm only with nospec", "vo,nospec,temp=3,qnorm": "qnorm excludes",
              "ladder,tau0=1,nospec,qnorm": "qnorm excludes", "vo,vomha,nospec,qnorm": "qnorm excludes"}
    pp = run("parse", CASES=json.dumps(list(PH_OK) + list(PH_BAD)))
    check(f"parser: arm d's and e's strings parse as written ({list(PH_OK)})", all(pp[s].get("ok") == v for s, v in PH_OK.items()))
    for s_, word in PH_BAD.items():
        check(f"PLANT_HEAD={s_!r} is rejected ({word})", word in pp[s_].get("raised", ""))
    for s_, word in (("nospec,temp=3,temp8p=2,mask", "temp8p excludes"), ("vo,nospec,temp=3,qnorm", "qnorm excludes")):
        o_, p_ = child("pnew", PLANT_HEAD=s_)
        check(f"PLANT_HEAD={s_!r} also fails the import", o_ is None and p_.returncode != 0 and word in p_.stderr)


    def qscale_file(name, sigma_l, sigma_bar, seen, classes=CLS, drop=()):
        """A toy PLANT_QSCALE file in rd_measure_sigma.py --qscale_out's format."""
        d = {"classes": list(classes), "sigma_l": torch.tensor(sigma_l, dtype=torch.float64), "sigma_bar": float(sigma_bar),
             "seen": torch.tensor(seen, dtype=torch.bool)}
        for k in drop:
            d.pop(k)
        path = os.path.join(TMPQ, name + ".pt")
        torch.save(d, path)
        return path


    SB = 1.6
    SIG = [SB / 10, SB * 10, SB, SB / 1.25, SB / 10]   # ratios 10 (clips to 2), 0.1 (to 0.5), 1, 1.25; c4 never seen (ratio 10)
    SEEN = [True, True, True, True, False]
    F_HAND = [min(2.0, max(0.5, SB / s)) if sn else 1.0 for s, sn in zip(SIG, SEEN)]
    qa = qscale_file("toy", SIG, SB, SEEN)
    q1 = run("qn", PLANT_HEAD="nospec,temp=3,qnorm", PLANT_QSCALE=qa)
    q1_out = LAST["stdout"]
    qh = run("qn", PLANT_HEAD="nospec,temp=3", F_HAND=json.dumps(F_HAND))
    check(f"qnorm: f = clip(sigma_bar / sigma_l, 0.5, 2): ratio 10 -> 2, 0.1 -> 0.5, 1 -> 1, 1.25 -> 1.25; the never-seen label "
          f"stays at 1 though its ratio is 10 (pv_qscale {q1['qscale']}, by hand {F_HAND})",
          q1["qscale"] == [2.0, 0.5, 1.0, 1.25, 1.0] and close(q1["qscale"], F_HAND, 1e-7))
    check("qnorm: W <- (W.float() * f).to(W.dtype) once at build: scaled rows changed, the f = 1 row and the never-seen row "
          "unchanged (exact); the queries stay bfloat16", q1["rows_scaled"] and q1["rows_equal"] == [False, False, True, False, True]
          and q1["dtype"] == "torch.bfloat16")
    check("qnorm,nospec,temp=3 = nospec,temp=3 on a model whose queries were multiplied by f by hand (identical queries and "
          "logits)", q1["W1"] == qh["W1"] and q1["logits"] == qh["logits"] and qh["qscale"] is None)
    check("qnorm: the gradient still reaches every planted query", q1["q_grad_rows"] is not None and all(g > 0 for g in q1["q_grad_rows"]))
    check("qnorm: buffer pv_qscale; PLANT_QSCALE recorded in the config; one [head variant] line with min, median, max of f",
          "pv_qscale" in q1["buffers"] and q1["config_qscale"] == qa and q1_out.count("[head variant] qnorm:") == 1
          and "min 0.5000, median 1.0000, max 2.0000; 1 labels at 0.5, 1 at 2; 1 never-seen labels kept at 1" in q1_out)
    qo = qscale_file("ones", [SB] * 5, SB, [True] * 5)
    q_one = run("qn", PLANT_HEAD="nospec,temp=3,qnorm", PLANT_QSCALE=qo)
    q_plain = run("qn", PLANT_HEAD="nospec,temp=3")
    check("qnorm with f = 1 for every label: queries unchanged and logits identical to plain nospec,temp=3 (exact)",
          q_one["W_unchanged"] and q_one["qscale"] == [1.0] * 5 and q_one["logits"] == q_plain["logits"])
    check("unset (plain nospec,temp=3): no pv_qscale, queries untouched, nothing added to the config",
          q_plain["qscale"] is None and q_plain["W_unchanged"] and q_plain["config_qscale"] is None and q_plain["buffers"] == ["pv_tau"])
    qcases = [["unset", None], ["missing file", os.path.join(TMPQ, "nope.pt")],
              ["wrong length", qscale_file("len6", SIG + [SB], SB, SEEN + [True], classes=CLS + ["c5"])],
              ["seen length", qscale_file("seen4", SIG, SB, SEEN[:4])],
              ["NaN sigma_l", qscale_file("nan", [SB, float("nan"), SB, SB, SB], SB, SEEN)],
              ["zero sigma_l", qscale_file("zero", [SB, 0.0, SB, SB, SB], SB, SEEN)],
              ["negative sigma_l (never-seen label)", qscale_file("neg", [SB, SB, SB, SB, -1.0], SB, SEEN)],
              ["sigma_bar 0", qscale_file("sbar0", SIG, 0.0, SEEN)],
              ["no seen key", qscale_file("noseen", SIG, SB, SEEN, drop=("seen",))]]
    qf = run("qnfail", PLANT_HEAD="nospec,temp=3,qnorm", CASES=json.dumps(qcases))
    check(f"qnorm raises at build: {[n for n, _ in qcases]}", all(qf[n].startswith("raised") for n, _ in qcases))
    check("qnorm, wrong length: the message names the classifier's label count", "the classifier has 5 labels" in qf["wrong length"])
    mk = run("mainchk", PART=PJ, QSC=qscale_file("main", SIG, SB, SEEN))
    check("main(): load_run_partition returns this run's labels_partition.json when its classes are this run's, in order; "
          "raises if it is missing, reordered or shorter", mk["part_ok"] == "ok" and mk["part_returned"]
          and all(mk[k].startswith("raised") for k in ("part_missing", "part_order", "part_short")))
    check("main(): check_qscale_classes passes for this run's classes in order and its zero labels; raises for another order, "
          "other never-seen labels or no file", mk["q_ok"] == "ok" and all(mk[k].startswith("raised") for k in ("q_order", "q_seen",
                                                                                                             "q_missing")))
    REF = os.environ.get("REF_SCRIPTS")   # a copy of the as-run scripts/ (e.g. git archive 691d6fd): unset = bit for bit the same
    if REF:
        strip = lambda d: {k: v for k, v in d.items() if k != "mc_file"}
        for which_, env_, new_ in (("plant", {}, p0), ("plant", {"PLANT_HEAD": "mask,temp=3"}, pt), ("base", {}, b0),
                                   ("pnew", {"PLANT_HEAD": "nospec,temp=3"}, pnw),
                                   ("pnew", {"PLANT_HEAD": "vo,nospec,temp=3", "PERTURB": "1"}, pbp),
                                   ("pnew", {"PLANT_HEAD": "ladder,tau0=0.5", "PERTURB": "1"}, pl)):
            ref_ = run(which_, cwd=REF, **env_)
            check(f"as-run code ({ref_['mc_file']}) = this code, bit for bit, for {which_} {env_ or 'unset'} (logits, references, "
                  f"gradients, parameter names)", ref_["mc_file"] != new_["mc_file"] and strip(ref_) == strip(new_))
    else:
        print("INFO REF_SCRIPTS not set: the bit-for-bit comparison with the as-run code is skipped")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


def test_head_variants():
    assert main(), "failed checks:\n" + "\n".join(FAILED)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
