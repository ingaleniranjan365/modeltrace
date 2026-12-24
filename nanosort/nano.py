"""Run the 3-layer nano GPT that sorts A/B/C (minGPT demo weights, as shipped with bbycroft/llm-viz) in numpy,
keeping every intermediate."""
import base64, json, itertools
import numpy as np

W = json.load(open("gpt-nano-sort-model.json"))
cfg = W.pop("config")
P = {k: np.frombuffer(base64.b64decode(v["data"]), dtype=np.float32).reshape(v["shape"]) for k, v in W.items()}
C, H, L = cfg["n_embd"], cfg["n_head"], cfg["n_layer"]; D = C // H

def ln(x, w, b):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b, mu, var

def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

def forward(tokens, ablate=None, keep=False):
    """ablate: set of (layer, head) whose output is zeroed, or ('mlp', layer)."""
    ablate = ablate or set()
    T = len(tokens); st = {}
    x = P["transformer.wte.weight"][tokens] + P["transformer.wpe.weight"][:T]
    st["embed"] = x.copy()
    for l in range(L):
        p = f"transformer.h.{l}."
        h, mu, var = ln(x, P[p+"ln_1.weight"], P[p+"ln_1.bias"])
        qkv = h @ P[p+"attn.c_attn.weight"].T + P[p+"attn.c_attn.bias"]
        q, k, v = np.split(qkv, 3, -1)
        q = q.reshape(T, H, D).transpose(1, 0, 2); k = k.reshape(T, H, D).transpose(1, 0, 2); v = v.reshape(T, H, D).transpose(1, 0, 2)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(D)
        s = np.where(np.tril(np.ones((T, T))) == 1, s, -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        z = a @ v
        for hh in range(H):
            if (l, hh) in ablate: z[hh] = 0
        zc = z.transpose(1, 0, 2).reshape(T, C)
        attn = zc @ P[p+"attn.c_proj.weight"].T + P[p+"attn.c_proj.bias"]
        x = x + attn
        h2, _, _ = ln(x, P[p+"ln_2.weight"], P[p+"ln_2.bias"])
        fc = h2 @ P[p+"mlp.c_fc.weight"].T + P[p+"mlp.c_fc.bias"]
        m = gelu(fc) @ P[p+"mlp.c_proj.weight"].T + P[p+"mlp.c_proj.bias"]
        if ("mlp", l) in ablate: m = m * 0
        x = x + m
        if keep: st[l] = dict(scores=s, pattern=a, z=z, attn=attn, fc=fc, mlp=m, resid=x.copy())
    hf, _, _ = ln(x, P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
    logits = hf @ P["lm_head.weight"].T
    return logits, st

def sort_with(seq, **kw):
    toks = list(seq)
    for _ in range(len(seq)):
        lg, _ = forward(toks, **kw); toks.append(int(lg[-1].argmax()))
    return toks[len(seq):]

if __name__ == "__main__":
    print(cfg, {k: v.shape for k, v in P.items() if "h." not in k})
    allseq = list(itertools.product(range(3), repeat=6))
    ok = sum(sort_with(s) == sorted(s) for s in allseq)
    print(f"sorts {ok}/{len(allseq)} of all length-6 inputs correctly")
