"""Activation patching. Pairs: clean input has one A where corrupt has B (all other letters equal).
At step k = nA(clean)-1 the clean answer is A, corrupt answer is B, and the earlier outputs fed in are identical.
Patch one piece of the clean run into the corrupt run and measure how much of the A-vs-B logit gap comes back."""
import numpy as np
from analyze import *
idx = {s: i for i, s in enumerate(SEQS)}
pairs = []
for s in SEQS:
    for j in range(6):
        if s[j] == 0:
            t = list(s); t[j] = 1; t = tuple(t)
            k = s.count(0) - 1
            pairs.append((idx[s], idx[t], j, k))
print(len(pairs), "pairs")
_, cc = run(X)
def ld(lg, rows, ks): return lg[rows, 5 + ks, 0] - lg[rows, 5 + ks, 1]
cl = np.array([p[0] for p in pairs]); co = np.array([p[1] for p in pairs]); js = np.array([p[2] for p in pairs]); ks = np.array([p[3] for p in pairs])
lg_all, _ = run(X)
LDc, LDx = ld(lg_all, cl, ks), ld(lg_all, co, ks)
print(f"mean logit gap A-B: clean {LDc.mean():.2f}, corrupt {LDx.mean():.2f}")
def patched(kind, l, sel):
    """sel(name-specific array, rows) -> mask over positions to copy from clean"""
    Xc = X[co]
    def hook(name, layer, val):
        if name != kind or layer != l: return None
        v = val.copy(); src = cc[(kind, l)][cl] if kind != "resid_pre" else None
        if kind == "resid_pre":
            src = cc[("resid_pre", l)][cl] if l < L else cc["resid_final"][cl]
        return sel(v, src)
    lg, _ = run(Xc, hook)
    rows = np.arange(len(pairs))
    return ((lg[rows, 5 + ks, 0] - lg[rows, 5 + ks, 1]) - LDx) / (LDc - LDx)
rows = np.arange(len(pairs))
print("\nResidual stream patching: fraction of the gap recovered, by layer and by which position is patched")
print("  positions: 'changed' = the input slot whose letter differs; 'query' = the slot predicting the answer; 'other' = all the rest")
for l in range(L + 1):
    out = {}
    for name in ["changed", "query", "other"]:
        def sel(v, src, name=name):
            m = np.zeros(v.shape[:2], bool)
            if name == "changed": m[rows, js] = True
            elif name == "query": m[rows, 5 + ks] = True
            else:
                m[:] = True; m[rows, js] = False; m[rows, 5 + ks] = False
            v[m] = src[m]; return v
        out[name] = patched("resid_pre", l, sel).mean()
    tag = f"before layer {l}" if l < L else "after last layer"
    print(f"  {tag:18s} changed {out['changed']:.2f}  query {out['query']:.2f}  other {out['other']:.2f}")
print("\nComponent patching at the query position only (one head's or MLP's output)")
for l in range(L):
    line = f"  layer {l}: "
    for hh in range(H):
        def sel(v, src, hh=hh):
            v[rows, hh, 5 + ks] = src[rows, hh, 5 + ks]; return v
        line += f"H{hh} {patched('heads', l, sel).mean():.2f}  "
    def sel(v, src):
        v[rows, 5 + ks] = src[rows, 5 + ks]; return v
    line += f"MLP {patched('mlp', l, sel).mean():.2f}"
    print(line)
print("\nSame, all three layer-0 heads together:", end=" ")
def sel(v, src):
    v[rows, :, 5 + ks] = src[rows, :, 5 + ks]; return v
print(f"{patched('heads', 0, sel).mean():.2f}")
