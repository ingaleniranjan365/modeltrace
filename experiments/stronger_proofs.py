"""Stronger tests of the first traces (23 Dec), on GPT-2 small with its open SAEs.

The first run showed that switching off the five features with the largest attribution collapses each prediction,
and that five random active features don't. That's expected, because those features were chosen for their
attribution. This run asks harder questions:

1. Matched controls: switch off features of about the same size instead of random ones (20 controls, with a p-value).
2. Later layers only: choose the top features from layers 6 to 11, so removing them can't simply break the sentence
   early on.
3. Specificity: switch off one prompt's features on every other prompt. Features that explain one prompt should hurt
   that prompt more than unrelated ones.
4. Held out: find the features shared by six landmark → city prompts, then switch them off on six other landmark
   prompts and on unrelated prompts.
5. Eiffel Tower: GPT-2 small said London (8%) narrowly over Paris (7%). Trace both answers and see what tips it.

Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

import torch

from modeltrace import core, export

FIRST = [
    "The Eiffel Tower is in the city of",
    "When Mary and John went to the store, John gave a drink to",
    "The capital of Japan is",
    "1, 2, 3, 4,",
]
TRAIN = [
    "The Eiffel Tower is in the city of",
    "The Colosseum is in the city of",
    "Big Ben is in the city of",
    "The Statue of Liberty is in the city of",
    "The Brandenburg Gate is in the city of",
    "The Kremlin is in the city of",
]
TEST = [
    "The Sydney Opera House is in the city of",
    "The Golden Gate Bridge is in the city of",
    "The Taj Mahal is in the city of",
    "The Space Needle is in the city of",
    "The Acropolis is in the city of",
    "Times Square is in the city of",
]
UNRELATED = [
    "1, 2, 3, 4,",
    "When Mary and John went to the store, John gave a drink to",
    "The opposite of hot is",
    "She poured the milk into her",
]


def pos_top(tr, k, min_layer=0):
    feats = [f for L in tr.layers if L["layer"] >= min_layer for f in L["features"] if f.attribution > 0]
    return sorted(feats, key=lambda f: -f.attribution)[:k]


def fmt(f):
    return f"{f.key()} {(f.label or '(no label)')[:70]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--controls", type=int, default=20)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from modeltrace.testing import tiny_lens
        lens, preset, late = tiny_lens(), "tiny", 1
    else:
        lens, preset, late = core.load("gpt2-small"), "gpt2-small", 6
    print(f"loaded {preset} and {len(lens.saes)} SAEs in {time.time() - t0:.0f}s", flush=True)
    res = {}
    traces = {}

    def tr(prompt, target=None):
        key = (prompt, target)
        if key not in traces:
            traces[key] = export.add_labels(core.trace(lens, prompt, top_k=10, target=target), preset)
        return traces[key]

    # 1 and 2: matched controls, all layers and later layers only
    res["matched"], res["late"] = [], []
    for p in FIRST:
        t = tr(p)
        for name, feats in (("matched", pos_top(t, 5)), ("late", pos_top(t, 5, late))):
            pr = core.prove(lens, p, feats, controls=a.controls, control="matched")
            res[name].append({"prompt": p, "prediction": t.prediction[0], "features": [fmt(f) for f in feats], **pr})
            print(f"[{name}] {p!r}: {pr['probability_before']} -> {pr['probability_after']}, matched controls "
                  f"{pr['control_drop_mean']} (max {pr['control_drop_max']}), p={pr['p_value']}", flush=True)

    # 3: specificity, each prompt's top-5 features switched off on every prompt (relative drop of that prompt's own top token)
    sets = {p: pos_top(tr(p), 5) for p in FIRST}
    matrix = {}
    for src, feats in sets.items():
        matrix[src] = {}
        for dst in FIRST:
            pr = core.prove(lens, dst, feats, controls=0)
            b = pr["probability_before"]
            matrix[src][dst] = round((b - pr["probability_after"]) / b, 3) if b else 0.0
    res["specificity"] = matrix
    print("specificity done", flush=True)

    # 4: held out, features shared across training city prompts
    count, info = Counter(), {}
    for p in TRAIN:
        for f in pos_top(tr(p), 10):
            count[(f.layer, f.id)] += 1
            info[(f.layer, f.id)] = f
    shared = [info[k] for k, n in count.most_common() if n >= 3][:8]
    if not shared:
        shared = [info[k] for k, _ in count.most_common(5)]
    held = []
    for group, prompts in (("train (chosen on these)", TRAIN), ("test: other landmarks", TEST), ("unrelated", UNRELATED)):
        for p in prompts:
            t = tr(p)
            pr = core.prove(lens, p, shared, controls=a.controls, control="matched")
            b = pr["probability_before"]
            held.append({"group": group, "prompt": p, "prediction": t.prediction[:3],
                         "relative_drop": round(pr["drop"] / b, 3) if b else 0.0,
                         "control_relative_drop": round(pr["control_drop_mean"] / b, 3) if b else 0.0, **pr})
            print(f"[held out] {group} {p!r}: {t.prediction[0]} {b} -> {pr['probability_after']} "
                  f"(top after {pr['top_token_after']!r})", flush=True)
    res["shared_features"] = [{"feature": fmt(f), "in_train_prompts": count[(f.layer, f.id)]} for f in shared]
    res["held_out"] = held

    # 5: Eiffel Tower, Paris against London
    e = FIRST[0]
    tp, tl = tr(e, " Paris"), tr(e, " London")
    attr_p = {f.key(): f for L in tp.layers for f in L["features"]}
    attr_l = {f.key(): f for L in tl.layers for f in L["features"]}
    both = set(attr_p) | set(attr_l)
    diff = []
    for k in both:
        f = attr_p.get(k) or attr_l.get(k)
        ap_, al_ = (attr_p[k].attribution if k in attr_p else None), (attr_l[k].attribution if k in attr_l else None)
        diff.append({"feature": fmt(f), "toward_paris": ap_, "toward_london": al_})
    for_l = sorted([d for d in diff if d["toward_london"] is not None and d["toward_paris"] is not None],
                   key=lambda d: -(d["toward_london"] - d["toward_paris"]))[:5]
    for_p = sorted([d for d in diff if d["toward_london"] is not None and d["toward_paris"] is not None],
                   key=lambda d: -(d["toward_paris"] - d["toward_london"]))[:5]
    london_feats = pos_top(tl, 5)
    paris_feats = pos_top(tp, 5)
    eiffel = {"prediction": tp.prediction,
              "london_features": [fmt(f) for f in london_feats], "paris_features": [fmt(f) for f in paris_feats],
              "favour_london_over_paris": for_l, "favour_paris_over_london": for_p, "ablations": {}}
    for name, feats in (("London's top 5 off", london_feats), ("Paris's top 5 off", paris_feats)):
        pp = core.prove(lens, e, feats, target=" Paris", controls=0)
        pl = core.prove(lens, e, feats, target=" London", controls=0)
        eiffel["ablations"][name] = {"paris": [pp["probability_before"], pp["probability_after"]],
                                     "london": [pl["probability_before"], pl["probability_after"]],
                                     "top_after": pp["top_token_after"]}
    res["eiffel"] = eiffel
    print("eiffel done", flush=True)

    meta = {"preset": preset, "torch": torch.__version__, "machine": platform.machine(), "python": platform.python_version(),
            "controls": a.controls, "late_layers_from": late, "seconds": round(time.time() - t0, 1)}
    json.dump({"meta": meta, **res}, open(out / "results.json", "w"), indent=2, default=str)

    short = {p: p if len(p) < 30 else p[:27] + "..." for p in FIRST}
    L = [f"# Stronger proofs: {preset}", "",
         "Feature labels are Neuronpedia's generated explanations: hypotheses. \"p\" is the share of matched controls "
         f"that did at least as much damage ({a.controls} controls; the smallest possible p is {1 / (a.controls + 1):.3f}).", "",
         "## 1. Matched controls (top 5 features by attribution, any layer)", "",
         "| Prompt | Prediction | p before → after | Matched controls: mean drop (max) | p |", "|---|---|---|---|---|"]
    for r in res["matched"]:
        L.append(f"| {r['prompt']} | {r['prediction'][0]!r} | {r['probability_before']} → {r['probability_after']} | "
                 f"{r['control_drop_mean']} ({r['control_drop_max']}) | {r['p_value']} |")
    L += ["", f"## 2. Later layers only (top 5 from layer {late} on)", "",
          "| Prompt | Features | p before → after | Top token after | Matched controls: mean (max) | p |", "|---|---|---|---|---|---|"]
    for r in res["late"]:
        L.append(f"| {r['prompt']} | {'<br>'.join(r['features'])} | {r['probability_before']} → {r['probability_after']} | "
                 f"{r['top_token_after']!r} | {r['control_drop_mean']} ({r['control_drop_max']}) | {r['p_value']} |")
    L += ["", "## 3. Specificity: one prompt's features switched off on every prompt", "",
          "Relative drop in each prompt's own top prediction (1.0 = gone, 0 = untouched). The diagonal should be large "
          "and the rest small.", "",
          "| Features from ↓ / tested on → | " + " | ".join(short[p] for p in FIRST) + " |", "|---|" + "---|" * len(FIRST)]
    for src, row in matrix.items():
        L.append(f"| {short[src]} | " + " | ".join(f"{row[d]:.2f}" for d in FIRST) + " |")
    L += ["", "## 4. Held out: features shared by landmark → city prompts", "",
          "Features in the top 10 (by attribution) of at least 3 of the 6 training prompts:", ""]
    L += [f"- {s['feature']} (in {s['in_train_prompts']} of 6)" for s in res["shared_features"]]
    L += ["", "Switched off together, on training prompts, new landmark prompts, and unrelated prompts:", "",
          "| Group | Prompt | Top predictions | Relative drop | Matched controls | Top token after |", "|---|---|---|---|---|---|"]
    for r in held:
        preds = ", ".join(f"{t!r} {p}" for t, p in r["prediction"])
        L.append(f"| {r['group']} | {r['prompt']} | {preds} | {r['relative_drop']:.2f} | {r['control_relative_drop']:.2f} | "
                 f"{r['top_token_after']!r} |")
    L += ["", "If these are general \"a city goes here\" features, the drop should be large on new landmark prompts and "
          "small on unrelated ones.", "",
          "## 5. Eiffel Tower: what tips GPT-2 small to London", "",
          f"Top predictions: {', '.join(f'{t!r} {p}' for t, p in eiffel['prediction'])}", "",
          "Features that push London more than Paris (attribution towards each):", "",
          "| Feature | → London | → Paris |", "|---|---|---|"]
    for d in for_l:
        L.append(f"| {d['feature']} | {d['toward_london']} | {d['toward_paris']} |")
    L += ["", "Features that push Paris more than London:", "", "| Feature | → London | → Paris |", "|---|---|---|"]
    for d in for_p:
        L.append(f"| {d['feature']} | {d['toward_london']} | {d['toward_paris']} |")
    L += ["", "| Switched off | Paris before → after | London before → after | Top token after |", "|---|---|---|---|"]
    for name, v in eiffel["ablations"].items():
        L.append(f"| {name} | {v['paris'][0]} → {v['paris'][1]} | {v['london'][0]} → {v['london'][1]} | {v['top_after']!r} |")
    L += ["", "## Caveats", "",
          "- Attribution is a first-order (gradient) estimate; it can rank features wrongly when effects aren't linear.",
          "- Switching features off subtracts them from the residual stream at the last token only.",
          "- Small model, small prompt sets: these are checks of the method, not general findings.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
