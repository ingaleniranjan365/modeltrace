"""MLP neurons: which matter, and what rule each implements.
Margins at output step k (answer position 5+k): dA = nA - k, dB = nA + nB - k. Correct letter: A if dA > 0, else B if dB > 0, else C."""
import numpy as np, json
from analyze import *
from nano import P
from nsutil import run_h, base, hid0, perms, dA, dB, K

def resample_neuron(l, n):
    accs = []
    for pm in perms:
        def hk(layer, h):
            if layer != l: return h
            h = h.copy(); h[:, :, n] = hid0[l][pm][:, :, n]; return h
        lg, _, _ = run_h(X, hk); accs.append(acc_by_pos(lg))
    return np.mean(accs, 0)

def margin(lg):
    """correct-letter logit minus best other, at the 6 answer positions"""
    z = lg[:, 5:11]; c = np.take_along_axis(z, Y[..., None], -1)[..., 0]
    o = z.copy(); np.put_along_axis(o, Y[..., None], -np.inf, -1)
    return c - o.max(-1)
m0 = margin(base)
out = {"layers": {}}
for l in range(L):
    nN = hid0[l].shape[-1]
    # cheap screen: logit-margin drop under one resample, then full test on the top 12
    drop = np.zeros(nN)
    pm = perms[0]
    for n in range(nN):
        def hk(layer, h, n=n):
            if layer != l: return h
            h = h.copy(); h[:, :, n] = hid0[l][pm][:, :, n]; return h
        lg, _, _ = run_h(X, hk)
        drop[n] = (m0 - margin(lg)).mean()
    top = np.argsort(-drop)[:12]
    rows = []
    for n in top:
        acc = resample_neuron(l, n)
        act = hid0[l][:, 5:11, n]          # 729 x 6, at the answer positions
        # what does the activation track? correlation with candidate features over all 729x6 answer positions
        feats = {"dA>0": (dA > 0), "dB>0": (dB > 0), "dA": dA, "dB": dB, "step": np.broadcast_to(K, dA.shape),
                 "answer=A": Y == 0, "answer=B": Y == 1, "answer=C": Y == 2}
        cors = {f: float(np.corrcoef(act.ravel(), v.astype(float).ravel())[0, 1]) for f, v in feats.items()}
        best = max(cors, key=lambda f: abs(cors[f]))
        # mean activation by dA and by dB (clipped to -3..3)
        tab_dA = {int(d): float(act[np.clip(dA, -3, 3) == d].mean()) for d in range(-3, 4) if (np.clip(dA, -3, 3) == d).any()}
        tab_dB = {int(d): float(act[np.clip(dB, -3, 3) == d].mean()) for d in range(-3, 4) if (np.clip(dB, -3, 3) == d).any()}
        # what it writes: its output direction read through the unembedding (ignoring final-LN centring)
        wout = P[f"transformer.h.{l}.mlp.c_proj.weight"][:, n]
        to_logits = P["lm_head.weight"] @ (wout * P["transformer.ln_f.weight"])
        rows.append(dict(neuron=int(n), margin_drop=float(drop[n]), all6=None, acc_by_step=[round(float(a), 3) for a in acc],
                         tracks=best, corr=round(cors[best], 3), corrs={k: round(v, 3) for k, v in cors.items()},
                         mean_by_dA=tab_dA, mean_by_dB=tab_dB, writes_logits_ABC=[round(float(v), 2) for v in to_logits]))
    # how few neurons carry the layer: keep only top-k (others resampled), accuracy
    keep = {}
    order = np.argsort(-drop)
    for k_ in [3, 6, 12, 24]:
        accs = []
        for pm2 in perms:
            def hk(layer, h, k_=k_, pm2=pm2):
                if layer != l: return h
                h2 = hid0[l][pm2].copy(); h2[:, :, order[:k_]] = h[:, :, order[:k_]]; return h2
            lg, _, _ = run_h(X, hk); accs.append(full_acc(lg))
        keep[k_] = round(float(np.mean(accs)), 3)
    out["layers"][l] = dict(top=rows, keep_only_top_k_all6=keep)
    print(f"\n=== layer {l} MLP: top neurons by logit-margin drop when resampled ===")
    print(" keep only the top-k neurons (rest resampled from other inputs), all-6 correct:", keep)
    for r in rows[:8]:
        print(f"  n{r['neuron']:3d} drop {r['margin_drop']:.2f}  acc/step {r['acc_by_step']}  tracks {r['tracks']} (r={r['corr']})  writes A/B/C {r['writes_logits_ABC']}")
        print(f"        mean act by dA(-3..3): {[round(v,2) for v in r['mean_by_dA'].values()]}   by dB: {[round(v,2) for v in r['mean_by_dB'].values()]}")
json.dump(out, open("step8_neurons.json", "w"), indent=1)
