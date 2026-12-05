"""Synthetic CPU checks of DescriptionEvidence (exact and ctx kernels).

    pytest tests/test_desc_head.py          (or, without pytest: python tests/test_desc_head.py)
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))


def test_description_evidence():
    import multilabel_classify as mc   # here, not at import: collecting the tests stays fast
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    L, K, N, B, T, H = 7, 12, 5, 3, 9, 16
    key_code = np.sort(rng.integers(0, L - 1, K))           # code L-1 has no keys
    keys = {"classes": [f"C{j}" for j in range(L)], "key_code": key_code, "key_tok": rng.integers(0, 100, K),
            "key_w": rng.random(K).astype(np.float32), "n_train": np.array([0, 1, 2, 5, 8, 30, 0])}
    present = rng.random((N, K)) < 0.3
    lam = keys["n_train"] / (keys["n_train"] + 1.0)
    note = torch.tensor([0, 3, 4])
    lg = torch.randn(B, L) * 0.7 - 3
    am = torch.ones(B, T, dtype=torch.long)
    am[1, 6:] = 0
    am[2, 4:] = 0


    def reference(lg, m, gamma=1.0):
        E = np.zeros((B, L), np.float64)
        for k in range(K):
            E[:, key_code[k]] += m[:, k] * keys["key_w"][k]
        x = lg.double().numpy()
        mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True)
        return mu + lam * (x - mu) + gamma * sd * E


    # exact
    h = mc.DescriptionEvidence(keys, present, gamma=1.0).eval()
    out = h(lg, note).double().numpy()
    ref = reference(lg, present[note.numpy()].astype(np.float64))
    print("exact: max abs diff", float(np.abs(out - ref).max()))
    assert np.allclose(out, ref, atol=1e-5)

    # ctx
    h2 = mc.DescriptionEvidence(keys, present, gamma=1.0, kernel="ctx", power=4.0).eval()
    G = F.normalize(torch.randn(K, H), dim=-1)
    c = torch.randn(H) * 0.1
    h2.set_key_states(G, c)
    hid = torch.randn(B, T, H, requires_grad=True)
    out2 = h2(lg, note, hid, am)
    x = F.normalize(hid.detach().float() - c, dim=-1).to(torch.bfloat16).float()
    sim = torch.einsum("bth,kh->btk", x, G.to(torch.bfloat16).float()).clamp_min(0)
    real = am.bool().clone()
    real[:, 0] = False
    real[torch.arange(B), am.sum(1) - 1] = False
    M = sim.masked_fill(~real[..., None], 0).amax(1).numpy()
    m = np.maximum(present[note.numpy()].astype(np.float64), M.astype(np.float64) ** 4)
    ref2 = reference(lg, m)
    print("ctx: max abs diff", float(np.abs(out2.detach().double().numpy() - ref2).max()))
    assert np.allclose(out2.detach().double().numpy(), ref2, atol=2e-3)
    # positions excluded from the match: BOS, EOS, padding
    assert not real[1, 5] and not real[1, 0] and real[1, 1] and not real[1, 7]
    # gradient: seen codes' evidence reaches the hidden states, never-seen codes' does not
    never = keys["n_train"] == 0
    g_seen = torch.autograd.grad(out2[:, ~never].sum(), hid, retain_graph=True)[0]
    g_never = torch.autograd.grad(out2[:, never].sum(), hid, retain_graph=True, allow_unused=True)[0]
    print("grad norm via seen codes", float(g_seen.norm()), "| via never-seen codes", 0.0 if g_never is None else float(g_never.norm()))
    assert float(g_seen.norm()) > 0 and (g_never is None or float(g_never.norm()) == 0.0)
    # grad wrt the logits is lam (mu and sd detached), in both kernels
    lg2 = lg.clone().requires_grad_(True)
    gl = torch.autograd.grad(h(lg2, note).sum(), lg2)[0]
    assert torch.allclose(gl, torch.as_tensor(lam, dtype=torch.float32).expand(B, L)), gl
    # dropout: training keeps (logit - mu) with probability lam
    h3 = mc.DescriptionEvidence(keys, present, head_dropout=True).train()
    keepf = np.mean([((h3(lg, note) - h(lg, note)).abs() > 1e-6).float().mean().item() for _ in range(200)])
    print("dropout changes", round(keepf, 3), "of the (chunk, code) terms on average")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    test_description_evidence()
