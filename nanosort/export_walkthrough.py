"""Export one input's full forward pass (every intermediate) plus the key experiment results, for the walkthrough page.
Input: C B A B B C, teacher-forced with its sorted output, so the 11 slots are C B A B B C A B B B C (the model reads
slots 0-10 and predicts the next letter at slots 5-10). Weights are not copied here: the page loads
gpt-nano-sort-model.json (from llm-viz) and can rerun the model itself."""
import json, numpy as np
from nano import P, L, H, C, D, ln, gelu
from analyze import X, run, lens, acc_by_pos, full_acc
LET = "ABC"
seq = [2, 1, 0, 1, 1, 2]
toks = np.array(seq + sorted(seq)[:5])
T = len(toks)
R = lambda a: np.round(np.asarray(a, dtype=float), 5).tolist()
fp = {"tokens": [LET[t] for t in toks], "token_ids": toks.tolist(), "predict_at_slots": list(range(5, 11)),
      "embed_token": R(P["transformer.wte.weight"][toks]), "embed_position": R(P["transformer.wpe.weight"][:T])}
x = P["transformer.wte.weight"][toks] + P["transformer.wpe.weight"][:T]
fp["resid_0"] = R(x)
mask = np.tril(np.ones((T, T))) == 1
layers = []
for l in range(L):
    p = f"transformer.h.{l}."; s = {}
    h, mu, var = ln(x, P[p+"ln_1.weight"], P[p+"ln_1.bias"])
    s["ln1"] = {"mean": R(mu[:, 0]), "var": R(var[:, 0]), "out": R(h)}
    qkv = h @ P[p+"attn.c_attn.weight"].T + P[p+"attn.c_attn.bias"]
    q, k, v = [a.reshape(T, H, D).transpose(1, 0, 2) for a in np.split(qkv, 3, -1)]
    sc = q @ k.transpose(0, 2, 1) / np.sqrt(D)
    scm = np.where(mask, sc, -np.inf)
    a = np.exp(scm - scm.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    z = a @ v
    Wo = P[p+"attn.c_proj.weight"].T
    heads = [z[hh] @ Wo[hh*D:(hh+1)*D] for hh in range(H)]
    s["heads"] = [{"q": R(q[hh]), "k": R(k[hh]), "v": R(v[hh]), "scores": [[round(float(sc[hh, i, j]), 5) if mask[i, j] else None for j in range(T)] for i in range(T)],
                   "pattern": R(a[hh]), "z": R(z[hh]), "out": R(heads[hh])} for hh in range(H)]
    attn = sum(heads) + P[p+"attn.c_proj.bias"]
    s["attn_out"] = R(attn); x = x + attn; s["resid_mid"] = R(x)
    h2, mu2, var2 = ln(x, P[p+"ln_2.weight"], P[p+"ln_2.bias"])
    s["ln2"] = {"mean": R(mu2[:, 0]), "var": R(var2[:, 0]), "out": R(h2)}
    fc = h2 @ P[p+"mlp.c_fc.weight"].T + P[p+"mlp.c_fc.bias"]
    s["mlp_pre"] = R(fc); s["mlp_post"] = R(gelu(fc))
    m = gelu(fc) @ P[p+"mlp.c_proj.weight"].T + P[p+"mlp.c_proj.bias"]
    s["mlp_out"] = R(m); x = x + m; s["resid_post"] = R(x)
    s["logit_lens_after_attn"] = R(lens(np.array(s["resid_mid"])))
    s["logit_lens_after_mlp"] = R(lens(x))
    layers.append(s)
fp["layers"] = layers
hf, muf, varf = ln(x, P["transformer.ln_f.weight"], P["transformer.ln_f.bias"])
logits = hf @ P["lm_head.weight"].T
pr = np.exp(logits - logits.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
fp["ln_final"] = {"mean": R(muf[:, 0]), "var": R(varf[:, 0]), "out": R(hf)}
fp["logits"] = R(logits); fp["probs"] = R(pr)
fp["predicted"] = [LET[i] for i in logits[5:].argmax(-1)]
assert fp["predicted"] == [LET[t] for t in sorted(seq)], fp["predicted"]

# experiments over all 729 inputs
lg, c = run(X)
lensacc = {"embeddings": R(acc_by_pos(lens(c["embed"])))}
for l in range(L):
    lensacc[f"after layer {l} attention"] = R(acc_by_pos(lens(c[("resid_mid", l)])))
    lensacc[f"after layer {l} MLP"] = R(acc_by_pos(lens(c[("resid_mid", l)] + c[("mlp", l)])))
rng = np.random.default_rng(0); perms = [rng.permutation(len(X)) for _ in range(5)]
def resample(kind, l, hh, perm):
    def hook(name, layer, val):
        if name != kind or layer != l: return None
        v = val.copy(); src = c[(kind, l)][perm]
        if kind == "heads":
            if hh == "all": v = src.copy()
            else: v[:, hh] = src[:, hh]
        else: v = src.copy()
        return v
    return hook
abl = []
for l in range(L):
    for kind, hh in [("heads", 0), ("heads", 1), ("heads", 2), ("heads", "all"), ("mlp", None)]:
        accs, alls = [], []
        for pm in perms:
            g, _ = run(X, resample(kind, l, hh, pm)); accs.append(acc_by_pos(g)); alls.append(full_acc(g))
        nm = f"layer {l} " + (f"head {hh}" if kind == "heads" and hh != "all" else ("all 3 heads" if kind == "heads" else "MLP"))
        abl.append({"part": nm, "all6": round(float(np.mean(alls)), 3), "acc_by_step": R(np.mean(accs, 0))})
neur = json.load(open("step8_neurons.json")); fams = json.load(open("step9_families.json")); off = json.load(open("step10_families_off.json"))
forms = json.load(open("step11_forms.json")); src = json.load(open("step12_layer1_sources.json"))
out = {"model": "nano-gpt sort (minGPT demo weights, via bbycroft/llm-viz): 3 layers, 3 heads, 48 dims, vocab A/B/C",
       "rule": "at output step k: A if k < nA, else B if k < nA+nB, else C (nA, nB = counts in the input)",
       "forward_pass": fp,
       "experiments_729_inputs": {"logit_lens_accuracy_by_step": lensacc, "resample_ablation": abl,
                                  "top_neurons": neur["layers"], "neuron_families": {"sizes": fams["family_sizes"], "neurons": fams["family_neurons"]},
                                  "families_switched_off": off, "residual_probes": forms, "layer1_source_resampling": src}}
json.dump(out, open("walkthrough-data.json", "w"), separators=(",", ":"))
import os; print("walkthrough-data.json", round(os.path.getsize("walkthrough-data.json") / 1024), "KB; predicted", "".join(fp["predicted"]))
