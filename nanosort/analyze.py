"""Teacher-forced analysis of the nano sort GPT over all 729 inputs."""
import itertools, numpy as np
import nano
from nano import P, L, H, C, D, ln, gelu
SEQS = list(itertools.product(range(3), repeat=6))
X = np.array([list(s) + sorted(s)[:5] for s in SEQS])          # 729 x 11 tokens fed in
Y = np.array([sorted(s) for s in SEQS])                          # targets at positions 5..10

def run(toks, hook=None):
    """Batched forward. hook(name, layer, value) may return a replacement. Returns logits and cache."""
    B, T = toks.shape; cache = {}
    x = P["transformer.wte.weight"][toks] + P["transformer.wpe.weight"][:T]
    cache["embed"] = x.copy()
    mask = np.tril(np.ones((T, T))) == 1
    for l in range(L):
        p = f"transformer.h.{l}."
        if hook:
            r = hook("resid_pre", l, x)
            if r is not None: x = r
        cache[("resid_pre", l)] = x.copy()
        h, _, _ = ln(x, P[p+"ln_1.weight"], P[p+"ln_1.bias"])
        qkv = h @ P[p+"attn.c_attn.weight"].T + P[p+"attn.c_attn.bias"]
        q, k, v = [a.reshape(B, T, H, D).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, -1)]
        s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
        s = np.where(mask, s, -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        cache[("pattern", l)] = a
        z = a @ v                                   # B H T D
        Wo = P[p+"attn.c_proj.weight"].T            # C x C, rows = concat head dims
        heads = np.stack([z[:, hh] @ Wo[hh*D:(hh+1)*D] for hh in range(H)], 1)  # B H T C
        if hook:
            r = hook("heads", l, heads)
            if r is not None: heads = r
        cache[("heads", l)] = heads
        attn = heads.sum(1) + P[p+"attn.c_proj.bias"]
        x = x + attn
        cache[("resid_mid", l)] = x.copy()
        h2, _, _ = ln(x, P[p+"ln_2.weight"], P[p+"ln_2.bias"])
        fc = h2 @ P[p+"mlp.c_fc.weight"].T + P[p+"mlp.c_fc.bias"]
        cache[("mlp_hidden", l)] = gelu(fc)
        m = gelu(fc) @ P[p+"mlp.c_proj.weight"].T + P[p+"mlp.c_proj.bias"]
        if hook:
            r = hook("mlp", l, m)
            if r is not None: m = r
        cache[("mlp", l)] = m
        x = x + m
    if hook:
        r = hook("resid_pre", L, x)
        if r is not None: x = r
    cache["resid_final"] = x
    hf, _, _ = ln(x, P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
    return hf @ P["lm_head.weight"].T, cache

def lens(x):
    hf, _, _ = ln(x, P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
    return hf @ P["lm_head.weight"].T

def acc_by_pos(logits):
    pred = logits[:, 5:11].argmax(-1)
    return (pred == Y).mean(0)

def full_acc(logits):
    return ((logits[:, 5:11].argmax(-1) == Y).all(1)).mean()
