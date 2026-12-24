"""Layer-1 heads, causally: resample the values they read from one group of source slots (taken from another input),
and see which group the sort depends on. Groups: input slots 0-4; slot 5 and the output slots 6.. (which, after layer 0,
already hold the full counts)."""
import numpy as np, json
from analyze import X, Y, L, H, D, C, full_acc, acc_by_pos
from nano import P, ln, gelu
rng = np.random.default_rng(2)
def run_v(toks, swap_slots=None, perm=None, layer=1):
    B, T = toks.shape
    x = P["transformer.wte.weight"][toks] + P["transformer.wpe.weight"][:T]
    mask = np.tril(np.ones((T, T))) == 1
    vs = {}
    for l in range(L):
        p = f"transformer.h.{l}."
        h, _, _ = ln(x, P[p+"ln_1.weight"], P[p+"ln_1.bias"])
        qkv = h @ P[p+"attn.c_attn.weight"].T + P[p+"attn.c_attn.bias"]
        q, k, v = [a.reshape(B, T, H, D).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, -1)]
        vs[l] = v
        if l == layer and swap_slots is not None:
            v = v.copy(); v[:, :, swap_slots] = run_v.clean_v[l][perm][:, :, swap_slots]
        s = np.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(D), -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(0, 2, 1, 3).reshape(B, T, C) @ P[p+"attn.c_proj.weight"].T + P[p+"attn.c_proj.bias"]
        h2, _, _ = ln(x, P[p+"ln_2.weight"], P[p+"ln_2.bias"])
        x = x + gelu(h2 @ P[p+"mlp.c_fc.weight"].T + P[p+"mlp.c_fc.bias"]) @ P[p+"mlp.c_proj.weight"].T + P[p+"mlp.c_proj.bias"]
    hf, _, _ = ln(x, P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
    return hf @ P["lm_head.weight"].T, vs
lg0, run_v.clean_v = run_v(X)
assert full_acc(lg0) == 1.0
res = {}
for layer in [1, 0]:
    for name, slots in [("inputs 0-4", list(range(5))), ("slot 5 and outputs 6-10", list(range(5, 11))), ("all slots", list(range(11)))]:
        a6, ab = [], []
        for _ in range(3):
            pm = rng.permutation(len(X)); lg, _ = run_v(X, slots, pm, layer)
            a6.append(full_acc(lg)); ab.append(acc_by_pos(lg))
        res[f"layer {layer}: {name}"] = dict(all6=round(float(np.mean(a6)), 3), acc_by_step=[round(float(v), 3) for v in np.mean(ab, 0)])
        print(f"  layer {layer} heads read resampled values at {name:24s}: all-6 {np.mean(a6):.2f}  by step {np.round(np.mean(ab, 0), 2)}")
json.dump(res, open("step12_layer1_sources.json", "w"), indent=1)
