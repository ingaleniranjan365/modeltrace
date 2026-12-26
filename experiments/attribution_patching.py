"""Attribution patching on IOI in GPT-2 small: score every attention head with one backward pass, and check it against
activation patching (one forward pass per head), which is the ground truth.

Activation patching copies one head's clean output into the corrupted run and measures how much of the logit
difference comes back: 144 extra forward passes per prompt for GPT-2 small's heads. Attribution patching estimates the
same number for every head at once with a first-order (linear) approximation:

    effect of head h  ≈  (clean output of h − corrupted output of h) · d(metric)/d(output of h), taken on the corrupted run

That takes one forward pass on each prompt and one backward pass (Nanda 2023; Syed et al. 2023, "Attribution Patching
Outperforms Automated Circuit Discovery"). Both are divided by the same gap (clean − corrupted logit difference), so
1.0 means "restores all of it" in both.

Metric: logit(right name) − logit(wrong name) at the last token. Prompts and corruptions as in ioi_patching.py.
Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

import torch

from modeltrace import core
from ioi_patching import NAMES, ROLE, TEMPLATES


def attribution(model, clean, corrupt, right: int, wrong: int) -> tuple[torch.Tensor, float, float]:
    """One forward pass on the clean prompt, one forward and one backward on the corrupted prompt.
    Returns (estimated recovery per head [layer, head], clean logit diff, corrupted logit diff)."""
    names = [f"blocks.{L}.attn.hook_z" for L in range(model.cfg.n_layers)]
    with torch.no_grad():
        clean_logits, cache = model.run_with_cache(clean, names_filter=lambda n: n in names)
    base_clean = core.logit_diff(clean_logits, right, wrong)
    acts, grads = {}, {}

    def keep_act(z, hook):
        acts[hook.name] = z.detach()

    def keep_grad(g, hook):
        grads[hook.name] = g.detach()

    model.reset_hooks()
    for n in names:
        model.add_hook(n, keep_act, dir="fwd")
        model.add_hook(n, keep_grad, dir="bwd")
    with torch.enable_grad():
        logits = model(corrupt)
        metric = logits[0, -1, right] - logits[0, -1, wrong]
        model.zero_grad(set_to_none=True)
        metric.backward()
    model.reset_hooks()
    base_corrupt = float(metric)
    span = base_clean - base_corrupt
    est = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)
    for L, n in enumerate(names):
        # z: [batch, position, head, d_head]; sum over everything but the head
        est[L] = ((cache[n] - acts[n]) * grads[n]).sum((0, 1, 3)) / span if abs(span) > 1e-6 else 0.0
    return est, base_clean, base_corrupt


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = math.sqrt(sum((x - ma) ** 2 for x in a)); vb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return cov / (va * vb) if va and vb else 0.0


def ranks(a: list[float]) -> list[float]:
    order = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for k, i in enumerate(order):
        r[i] = float(k)
    return r


def run(model, prompts, label: str) -> dict:
    act_all, att_all = [], []
    t_act = t_att = 0.0
    for i, p in enumerate(prompts):
        right, wrong = model.to_single_token(p["right"]), model.to_single_token(p["wrong"])
        t = time.time(); h = core.patch_heads(model, p["ct"], p["kt"], right, wrong); t_act += time.time() - t
        t = time.time(); est, _, _ = attribution(model, p["ct"], p["kt"], right, wrong); t_att += time.time() - t
        act_all.append(h["recovery"]); att_all.append(est)
        print(f"[{label} {i + 1}/{len(prompts)}] {p['clean']!r}", flush=True)
    act = torch.stack(act_all).mean(0); att = torch.stack(att_all).mean(0)
    L, H = act.shape
    names = [f"{l}.{h}" for l in range(L) for h in range(H)]
    a, b = act.flatten().tolist(), att.flatten().tolist()
    top_act = sorted(range(len(a)), key=lambda i: -abs(a[i]))[:12]
    top_att = sorted(range(len(b)), key=lambda i: -abs(b[i]))[:12]
    by_layer = []
    for l in range(L):
        sa, sb = act[l].tolist(), att[l].tolist()
        by_layer.append({"layer": l, "pearson": round(pearson(sa, sb), 3), "act_abs_sum": round(sum(map(abs, sa)), 3),
                         "att_abs_sum": round(sum(map(abs, sb)), 3)})
    worst = sorted(range(len(a)), key=lambda i: -abs(a[i] - b[i]))[:8]
    return {"label": label, "pairs": len(prompts), "pearson": pearson(a, b), "spearman": pearson(ranks(a), ranks(b)),
            "top12_overlap": len(set(top_act) & set(top_att)),
            "top_by_activation": [(names[i], round(a[i], 3), round(b[i], 3)) for i in top_act],
            "top_by_attribution": [(names[i], round(b[i], 3), round(a[i], 3)) for i in top_att],
            "biggest_gaps": [(names[i], round(a[i], 3), round(b[i], 3)) for i in worst],
            "by_layer": by_layer, "seconds_activation": round(t_act, 1), "seconds_attribution": round(t_att, 1),
            "activation": act.tolist(), "attribution": att.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=6, help="name pairs per template")
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from modeltrace.testing import tiny_lens
        model = tiny_lens().model
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    names = []
    for n in NAMES:
        try:
            model.to_single_token(n); names.append(n)
        except Exception:  # noqa: BLE001
            pass
    sets = {}
    for corruption in ("s2", "abc"):
        rng = random.Random(0); ps = []
        for tpl in TEMPLATES:
            for _ in range(a.pairs):
                A, B, C, D, E = rng.sample(names, 5)
                clean = tpl.format(A=A, B=B, S=B)
                corrupt = tpl.format(A=A, B=B, S=A) if corruption == "s2" else tpl.format(A=C, B=D, S=E)
                ct, kt = model.to_tokens(clean), model.to_tokens(corrupt)
                if ct.shape == kt.shape:
                    ps.append({"clean": clean, "corrupt": corrupt, "right": A, "wrong": B, "ct": ct, "kt": kt})
        sets[corruption] = ps
    results = {c: run(model, ps, c) for c, ps in sets.items()}
    meta = {"model": "tiny (code check only)" if a.tiny else "gpt2-small", "torch": torch.__version__,
            "machine": platform.machine(), "python": platform.python_version(), "seconds": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "results": results}, open(out / "results.json", "w"), indent=2)

    L = [f"# Attribution patching against activation patching: {meta['model']}", "",
         "Both estimate how much of the IOI logit difference one attention head restores when its clean output is put "
         "into the corrupted run (1.0 = all of it). Activation patching measures it with one forward pass per head; "
         "attribution patching estimates every head at once from one backward pass (a straight-line approximation).", ""]
    for c, r in results.items():
        desc = "only the repeated name changes (the right answer flips)" if c == "s2" else "three new names (no right answer)"
        L += [f"## Corruption: {c}, {desc}", "",
              f"{r['pairs']} prompt pairs. Over all 144 heads: Pearson correlation **{r['pearson']:.2f}**, rank "
              f"correlation **{r['spearman']:.2f}**; **{r['top12_overlap']} of the top 12** heads by size are the same.", "",
              f"Time on this machine: activation patching {r['seconds_activation']:.0f} s, attribution patching "
              f"{r['seconds_attribution']:.0f} s "
              f"({r['seconds_activation'] / max(r['seconds_attribution'], 1e-9):.0f}× faster).", "",
              "Top heads by activation patching (the ground truth):", "",
              "| Head | Activation patching | Attribution patching | Role in the published circuit |", "|---|---|---|---|"]
        L += [f"| {h} | {x:.3f} | {y:.3f} | {ROLE.get(h, '—')} |" for h, x, y in r["top_by_activation"]]
        L += ["", "Where the two disagree most:", "", "| Head | Activation | Attribution | Role |", "|---|---|---|---|"]
        L += [f"| {h} | {x:.3f} | {y:.3f} | {ROLE.get(h, '—')} |" for h, x, y in r["biggest_gaps"]]
        L += ["", "Agreement by layer (Pearson over the 12 heads in each layer, and how much each method assigns to the layer):", "",
              "| Layer | Pearson | Sum of abs. activation | Sum of abs. attribution |", "|---|---|---|---|"]
        L += [f"| {d['layer']} | {d['pearson']:.2f} | {d['act_abs_sum']:.2f} | {d['att_abs_sum']:.2f} |" for d in r["by_layer"]]
        L += [""]
    L += ["## Caveats", "",
          "- Attribution patching is a first-order estimate. It is known to be weakest where a head's effect is large and "
          "nonlinear, for example early heads whose change alters later attention patterns, and on heads whose output "
          "is saturated.",
          "- Activation patching one head at a time is itself only one kind of ground truth: it misses heads that matter "
          "only together, and backup heads.",
          f"- {results['s2']['pairs']} prompt pairs per corruption from {len(TEMPLATES)} templates; the published work used hundreds.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
