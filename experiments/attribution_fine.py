"""Attribution patching at fine grain on IOI: every head at every position, and every MLP neuron, from one backward
pass per prompt; then activation patching on the top components to check them.

At this grain activation patching alone would need about 144 x 15 head-positions + 12 x 3,072 neurons, roughly 39,000
forward passes per prompt. Attribution patching needs one backward pass. The top 15 of each kind are then measured
directly with activation patching, so the estimate is checked where it matters.

Corruption s2 (only the repeated name changes), as in ioi_patching_s2.py. Metric: logit(right) − logit(wrong) at the
last token, shown as recovery (1.0 = restores the whole gap). Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

from modeltrace import core
from ioi_patching import NAMES, ROLE, TEMPLATES

POS_NAMES = ["A", "B", "S2", "END"]


def caches(model, clean, corrupt, right, wrong, names):
    with torch.no_grad():
        cl_logits, cl = model.run_with_cache(clean, names_filter=lambda n: n in names)
    acts, grads = {}, {}
    model.reset_hooks()
    for n in names:
        model.add_hook(n, lambda x, hook: acts.__setitem__(hook.name, x.detach()), dir="fwd")
        model.add_hook(n, lambda g, hook: grads.__setitem__(hook.name, g.detach()), dir="bwd")
    with torch.enable_grad():
        lg = model(corrupt)
        m = lg[0, -1, right] - lg[0, -1, wrong]
        model.zero_grad(set_to_none=True)
        m.backward()
    model.reset_hooks()
    return cl, acts, grads, core.logit_diff(cl_logits, right, wrong), float(m)


def patched(model, corrupt, right, wrong, name, fn) -> float:
    with torch.no_grad():
        return core.logit_diff(model.run_with_hooks(corrupt, fwd_hooks=[(name, fn)]), right, wrong)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from modeltrace.testing import tiny_lens
        model = tiny_lens().model
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    cfg = model.cfg
    names_ok = []
    for n in NAMES:
        try:
            model.to_single_token(n); names_ok.append(n)
        except Exception:  # noqa: BLE001
            pass
    rng = random.Random(0); prompts = []
    for tpl in TEMPLATES:
        for _ in range(a.pairs):
            A, B = rng.sample(names_ok, 2)
            clean, corrupt = tpl.format(A=A, B=B, S=B), tpl.format(A=A, B=B, S=A)
            ct, kt = model.to_tokens(clean), model.to_tokens(corrupt)
            if ct.shape != kt.shape:
                continue
            st = model.to_str_tokens(clean)
            pos = {"A": st.index(A), "B": st.index(B), "S2": len(st) - 1 - st[::-1].index(B), "END": len(st) - 1}
            prompts.append({"clean": clean, "ct": ct, "kt": kt, "right": A, "wrong": B, "pos": pos})
    zn = [f"blocks.{L}.attn.hook_z" for L in range(cfg.n_layers)]
    mn = [f"blocks.{L}.mlp.hook_post" for L in range(cfg.n_layers)]
    # heads at the four named positions (positions differ between templates, so they're aligned by role), neurons
    # summed over positions
    head_pos = torch.zeros(cfg.n_layers, cfg.n_heads, len(POS_NAMES))
    neuron = torch.zeros(cfg.n_layers, cfg.d_mlp)
    store = []
    t_att = time.time()
    for i, p in enumerate(prompts):
        right, wrong = model.to_single_token(p["right"]), model.to_single_token(p["wrong"])
        cl, ac, gr, base_c, base_k = caches(model, p["ct"], p["kt"], right, wrong, set(zn + mn))
        span = base_c - base_k
        for L, n in enumerate(zn):
            eff = ((cl[n] - ac[n]) * gr[n]).sum(-1)[0] / span  # [position, head]
            for j, k in enumerate(POS_NAMES):
                head_pos[L, :, j] += eff[p["pos"][k]] / len(prompts)
        for L, n in enumerate(mn):
            neuron[L] += ((cl[n] - ac[n]) * gr[n]).sum((0, 1)) / span / len(prompts)
        store.append((p, right, wrong, base_c, base_k))
        print(f"[attribution {i + 1}/{len(prompts)}]", flush=True)
    t_att = time.time() - t_att

    hp = [((L, h, j), float(head_pos[L, h, j])) for L in range(cfg.n_layers) for h in range(cfg.n_heads) for j in range(len(POS_NAMES))]
    top_hp = sorted(hp, key=lambda x: -abs(x[1]))[:a.top]
    nr = [((L, j), float(neuron[L, j])) for L in range(cfg.n_layers) for j in range(cfg.d_mlp)]
    top_n = sorted(nr, key=lambda x: -abs(x[1]))[:a.top]

    # check the top components with activation patching
    t_act = time.time()
    meas_hp, meas_n = {}, {}
    for p, right, wrong, base_c, base_k in store:
        span = base_c - base_k
        with torch.no_grad():
            _, cl = model.run_with_cache(p["ct"], names_filter=lambda n: n in set(zn + mn))
        for (L, h, j), _ in top_hp:
            pos = p["pos"][POS_NAMES[j]]
            def fn(z, hook, h=h, pos=pos, L=L):
                z = z.clone(); z[:, pos, h] = cl[zn[L]][:, pos, h]; return z
            meas_hp[(L, h, j)] = meas_hp.get((L, h, j), 0.0) + (patched(model, p["kt"], right, wrong, zn[L], fn) - base_k) / span / len(store)
        for (L, j), _ in top_n:
            def fn(x, hook, j=j, L=L):
                x = x.clone(); x[:, :, j] = cl[mn[L]][:, :, j]; return x
            meas_n[(L, j)] = meas_n.get((L, j), 0.0) + (patched(model, p["kt"], right, wrong, mn[L], fn) - base_k) / span / len(store)
    t_act = time.time() - t_act

    res = {"meta": {"model": "tiny (code check only)" if a.tiny else "gpt2-small", "pairs": len(prompts), "torch": torch.__version__,
                    "machine": platform.machine(), "seconds": round(time.time() - t0, 1), "seconds_attribution": round(t_att, 1),
                    "seconds_checking_top": round(t_act, 1)},
           "top_head_positions": [{"head": f"{L}.{h}", "position": POS_NAMES[j], "attribution": round(v, 4),
                                   "activation": round(meas_hp[(L, h, j)], 4), "role": ROLE.get(f"{L}.{h}", "")} for (L, h, j), v in top_hp],
           "top_neurons": [{"neuron": f"L{L}.N{j}", "attribution": round(v, 4), "activation": round(meas_n[(L, j)], 4)} for (L, j), v in top_n],
           "neuron_attribution_by_layer": [round(float(neuron[L].abs().sum()), 4) for L in range(cfg.n_layers)],
           "head_position_attribution": head_pos.tolist()}
    json.dump(res, open(out / "results.json", "w"), indent=2)
    n_forward = cfg.n_layers * cfg.n_heads * int(prompts[0]["ct"].shape[1]) + cfg.n_layers * cfg.d_mlp
    sign_ok_hp = sum(1 for d in res["top_head_positions"] if d["attribution"] * d["activation"] > 0)
    sign_ok_n = sum(1 for d in res["top_neurons"] if d["attribution"] * d["activation"] > 0)
    L_ = [f"# Attribution patching at fine grain: {res['meta']['model']}, s2 corruption", "",
          f"{len(prompts)} prompt pairs. One backward pass per prompt scored every head at every position and all "
          f"{cfg.n_layers * cfg.d_mlp:,} MLP neurons ({t_att:.0f} s in total). Activation patching on everything would take about "
          f"{n_forward:,} forward passes per prompt; here only the top {a.top} of each kind were measured that way ({t_act:.0f} s).", "",
          "## Heads, by position", "",
          f"Attribution and activation patching agree on the sign for {sign_ok_hp} of the top {a.top}.", "",
          "| Head | Position | Attribution | Activation (measured) | Role in the published circuit |", "|---|---|---|---|---|"]
    L_ += [f"| {d['head']} | {d['position']} | {d['attribution']:.3f} | {d['activation']:.3f} | {d['role'] or '—'} |" for d in res["top_head_positions"]]
    L_ += ["", "## MLP neurons (all positions)", "", f"Same sign for {sign_ok_n} of the top {a.top}.", "",
           "| Neuron | Attribution | Activation (measured) |", "|---|---|---|"]
    L_ += [f"| {d['neuron']} | {d['attribution']:.3f} | {d['activation']:.3f} |" for d in res["top_neurons"]]
    L_ += ["", "Total size of neuron attributions by layer (where the MLPs matter for this task):", "",
           "| Layer | " + " | ".join(str(i) for i in range(cfg.n_layers)) + " |", "|---|" + "---|" * cfg.n_layers,
           "| sum of abs. | " + " | ".join(f"{v:.2f}" for v in res["neuron_attribution_by_layer"]) + " |", "",
           "## Caveats", "",
           "- Positions are aligned by role (A, B, S2, END); other positions are not reported for heads.",
           "- A single neuron's effect is small, so the neuron numbers are close to noise for most neurons; only the top "
           "few are worth reading.", ""]
    (out / "RESULTS.md").write_text("\n".join(L_))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
