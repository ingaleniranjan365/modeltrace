"""(a) the form of the count in the residual stream, (b) what the layer-1 heads read, (c) why MLP2 is strong but redundant."""
import numpy as np, json
from analyze import X, Y, run, lens, L, H, D, C, SEQS
from nano import P, ln
rng = np.random.default_rng(1)
lg, cc = run(X)
nA = (X[:, :6] == 0).sum(1); nB = (X[:, :6] == 1).sum(1); nAB = nA + nB
K = np.arange(6); dA = nA[:, None] - K; dB = nAB[:, None] - K
out = {}

def r2(feats, target):
    """held-out R^2 of a linear probe (half the inputs to fit, half to test)"""
    n = len(target); idx = rng.permutation(n); tr, te = idx[: n // 2], idx[n // 2:]
    A = np.c_[feats, np.ones(n)]
    w, *_ = np.linalg.lstsq(A[tr], target[tr], rcond=None)
    pred = A[te] @ w; return 1 - ((pred - target[te]) ** 2).sum() / ((target[te] - target[te].mean()) ** 2).sum()

# (a) probes at the answer positions, pooled over the six steps
stages = [("embeddings", cc["embed"])] + [(f"after layer {l} attention", cc[("resid_mid", l)]) for l in range(L)] + \
         [(f"after layer {l} (MLP)", cc[("resid_pre", l + 1)] if l + 1 < L else cc["resid_final"]) for l in range(L)]
order = ["embeddings", "after layer 0 attention", "after layer 0 (MLP)", "after layer 1 attention", "after layer 1 (MLP)", "after layer 2 attention", "after layer 2 (MLP)"]
stages = sorted(stages, key=lambda s: order.index(s[0]))
targets = {"nA": np.repeat(nA, 6), "nA+nB": np.repeat(nAB, 6), "step": np.tile(K, len(X)),
           "dA = nA - step": dA.ravel(), "dB = nA+nB - step": dB.ravel(),
           "[dA > 0] (answer is A)": (dA > 0).ravel().astype(float), "[dB <= 0] (answer is C)": (dB <= 0).ravel().astype(float)}
tab = {}
print("(a) linear probe R^2 at the answer positions (all 6 steps pooled, held-out half of inputs)")
print("    " + " | ".join(f"{t[:22]:>22s}" for t in targets))
for name, x in stages:
    feats = x[:, 5:11].reshape(-1, C)
    row = {t: round(float(r2(feats, v)), 3) for t, v in targets.items()}
    tab[name] = row
    print(f"  {name:26s} " + " | ".join(f"{row[t]:22.2f}" for t in targets))
out["probe_answer_positions"] = tab

# 2D picture after layer 1 attention: project onto the fitted nA and nA+nB directions
x = cc[("resid_mid", 1)][:, 5:11].reshape(-1, C)
A1 = np.c_[x, np.ones(len(x))]
wA, *_ = np.linalg.lstsq(A1, targets["nA"], rcond=None); wAB, *_ = np.linalg.lstsq(A1, targets["nA+nB"], rcond=None)
uA, uAB = wA[:-1] / np.linalg.norm(wA[:-1]), wAB[:-1] / np.linalg.norm(wAB[:-1])
cos = float(uA @ uAB)
print(f"\n    cosine between the nA and nA+nB probe directions after layer 1 attention: {cos:.2f}")
grid = {}
pa, pab = A1 @ wA, A1 @ wAB
for a in range(7):
    for ab in range(a, 7):
        m = (targets["nA"] == a) & (targets["nA+nB"] == ab)
        if m.any(): grid[f"{a},{ab}"] = [round(float(pa[m].mean()), 2), round(float(pab[m].mean()), 2)]
out["count_plane_after_L1_attention"] = dict(cosine_nA_vs_nAB=round(cos, 3), mean_projection_by_nA_nAB=grid)
# also: does the step live on its own direction? probe the step with input counts held out
# (b) layer-1 heads: where does their attention go, and which sources carry the count?
pat = cc[("pattern", 1)]                     # B H T T
print("\n(b) layer-1 heads at the answer position 5+k: attention mass on input slots 0-4, slot 5 (last input), and the output slots 6..5+k")
rows_b = {}
for h in range(H):
    m = []
    for k in range(6):
        q = 5 + k; a = pat[:, h, q, : q + 1]
        m.append([round(float(a[:, :5].sum(1).mean()), 2), round(float(a[:, 5].mean()), 2), round(float(a[:, 6:].sum(1).mean()), 2) if k else 0.0])
    rows_b[h] = m
    print(f"  head {h}: per step [inputs 0-4, slot 5, outputs] {m}")
# per-source contribution of layer-1 heads at the answer position, split by source group, then probe the counts
Wv = P["transformer.h.1.attn.c_attn.weight"][2 * C:3 * C].T; bv = P["transformer.h.1.attn.c_attn.bias"][2 * C:]
Wo = P["transformer.h.1.attn.c_proj.weight"].T
h1, _, _ = ln(cc[("resid_pre", 1)], P["transformer.h.1.ln_1.weight"], P["transformer.h.1.ln_1.bias"])
V = (h1 @ Wv + bv).reshape(len(X), -1, H, D)  # B T H D
contrib = {"inputs 0-4": [], "slots 5+ (last input and outputs)": []}
for k in range(6):
    q = 5 + k
    for grp, sl in [("inputs 0-4", slice(0, 5)), ("slots 5+ (last input and outputs)", slice(5, q + 1))]:
        tot = 0
        for h in range(H):
            w = pat[:, h, q, sl]                          # B x S
            tot = tot + np.einsum("bs,bsd->bd", w, V[:, sl, h]) @ Wo[h * D:(h + 1) * D]
        contrib[grp].append(tot)
res_b = {}
for grp in contrib:
    f = np.concatenate(contrib[grp])                     # (6*B) x C, ordered by step then input
    tA = np.concatenate([nA] * 6); tAB = np.concatenate([nAB] * 6); tdA = np.concatenate([dA[:, k] for k in range(6)]); tdB = np.concatenate([dB[:, k] for k in range(6)])
    res_b[grp] = {"nA": round(float(r2(f, tA)), 3), "nA+nB": round(float(r2(f, tAB)), 3), "dA": round(float(r2(f, tdA)), 3), "dB": round(float(r2(f, tdB)), 3),
                  "norm": round(float(np.linalg.norm(f, axis=1).mean()), 2)}
    print(f"  layer-1 heads' output coming from {grp:34s}: probe R^2 {res_b[grp]}")
# what do positions 5.. hold before layer 1? the counts are only complete at slots >= 5 (causal: slot j sees inputs 0..j)
pre = cc[("resid_pre", 1)]
slot_r2 = {j: round(float(r2(pre[:, j], nA.astype(float))), 3) for j in range(11)}
print("  nA readable (R^2) at each slot before layer 1:", slot_r2)
out["layer1_heads"] = dict(attention_mass_by_step=rows_b, probe_of_contribution_by_source=res_b, nA_R2_by_slot_before_layer1=slot_r2)
# (c) MLP2: decided before it? how big is its vote?
def margin(z):
    c = np.take_along_axis(z, Y[..., None], -1)[..., 0]; o = z.copy(); np.put_along_axis(o, Y[..., None], -np.inf, -1); return c - o.max(-1)
pre2 = lens(cc[("resid_mid", 2)])[:, 5:11]; fin = lg[:, 5:11]
m_pre, m_fin = margin(pre2), margin(fin)
right_before = float((pre2.argmax(-1) == Y).mean())
# direct logit effect of MLP2 (through the final LN scale of the full stream)
_, mu, var = ln(cc["resid_final"], P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
mlp2 = cc[("mlp", 2)]
dla = ((mlp2 - mlp2.mean(-1, keepdims=True)) / np.sqrt(var + 1e-5) * P["transformer.ln_f.weight"]) @ P["lm_head.weight"].T
dla = dla[:, 5:11]
dla_margin = margin(dla + 0) if False else (np.take_along_axis(dla, Y[..., None], -1)[..., 0] - np.where(np.eye(3, dtype=bool)[Y], -np.inf, dla).max(-1))
agree = float((dla.argmax(-1) == Y).mean())
# a resampled MLP2: its vote comes from another input; how often does that wrong vote outweigh the stream's margin?
pm = rng.permutation(len(X))
print(f"\n(c) MLP2: the stream before MLP2 already picks the right letter at {right_before:.3f} of the 729x6 answer positions")
print(f"    median correct-minus-best-other margin: before MLP2 {np.median(m_pre):.2f}, after {np.median(m_fin):.2f} (final LN scale differs, so compare loosely)")
print(f"    MLP2's own direct vote picks the right letter at {agree:.3f}; median size of its vote (margin) {np.median(dla_margin):.2f}")
out["mlp2"] = dict(stream_right_before_mlp2=round(right_before, 4), median_margin_before=round(float(np.median(m_pre)), 2), median_margin_after=round(float(np.median(m_fin)), 2),
                   mlp2_direct_vote_right=round(agree, 4), mlp2_median_vote_margin=round(float(np.median(dla_margin)), 2))
json.dump(out, open("step11_forms.json", "w"), indent=1)
