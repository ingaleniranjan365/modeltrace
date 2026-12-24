"""Shared helpers for the neuron experiments (step8-step11): a forward pass with a hook on the MLP hidden layer.
Margins at output step k (answer position 5+k): dA = nA - k, dB = nA + nB - k. Correct letter: A if dA > 0, else B if dB > 0, else C."""
import numpy as np
from analyze import *
from nano import P, L, ln, gelu
rng = np.random.default_rng(0)
nA = (X[:, :6] == 0).sum(1); nB = (X[:, :6] == 1).sum(1)
K = np.arange(6)
dA = nA[:, None] - K[None]; dB = (nA + nB)[:, None] - K[None]     # 729 x 6

def run_h(toks, hidden_hook=None):
    """like analyze.run, with a hook on the MLP hidden layer (after GELU): hidden_hook(layer, h) -> h"""
    B, T = toks.shape; cache = {}
    x = P["transformer.wte.weight"][toks] + P["transformer.wpe.weight"][:T]
    mask = np.tril(np.ones((T, T))) == 1
    for l in range(L):
        p = f"transformer.h.{l}."
        h, _, _ = ln(x, P[p+"ln_1.weight"], P[p+"ln_1.bias"])
        qkv = h @ P[p+"attn.c_attn.weight"].T + P[p+"attn.c_attn.bias"]
        q, k, v = [a.reshape(B, T, H, D).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, -1)]
        s = np.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(D), -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        z = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        x = x + z @ P[p+"attn.c_proj.weight"].T + P[p+"attn.c_proj.bias"]
        h2, _, _ = ln(x, P[p+"ln_2.weight"], P[p+"ln_2.bias"])
        hid = gelu(h2 @ P[p+"mlp.c_fc.weight"].T + P[p+"mlp.c_fc.bias"])
        if hidden_hook: hid = hidden_hook(l, hid)
        cache[l] = hid
        x = x + hid @ P[p+"mlp.c_proj.weight"].T + P[p+"mlp.c_proj.bias"]
    hf, _, _ = ln(x, P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
    return hf @ P["lm_head.weight"].T, cache, x

base, hid0, xfin = run_h(X)
assert full_acc(base) == 1.0
perms = [rng.permutation(len(X)) for _ in range(3)]
