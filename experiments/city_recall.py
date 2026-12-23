"""Where GPT-2 small recalls a landmark's city, and why it says London for the Eiffel Tower.

The stronger-proofs run found that the top features at the last token are generic "a city goes here" features: they
raise every city, London more than Paris, and switching them off leaves Paris on top. So which parts of the model
carry the specific city? Three standard views, model only (no SAEs):

1. Logit lens: read the residual stream at each layer as if it were the last layer. At which layer does the right
   city become likely?
2. Direct logit attribution: split the final residual stream into what each attention head and each MLP wrote, and
   measure how much each one pushes the right city over its main rival.
3. Attention: do the heads that push the right city look back at the landmark's tokens?

Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

CASES = [  # prompt, right city (first token), the rival it's compared with
    ("The Eiffel Tower is in the city of", " Paris", " London"),
    ("The Colosseum is in the city of", " Rome", " London"),
    ("The Brandenburg Gate is in the city of", " Berlin", " Cologne"),
    ("The Sydney Opera House is in the city of", " Sydney", " Melbourne"),
    ("The Golden Gate Bridge is in the city of", " San", " Oakland"),
    ("Times Square is in the city of", " New", " Los"),
    ("The Kremlin is in the city of", " Moscow", " Sochi"),
    ("The Acropolis is in the city of", " Athens", " London"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true", help="check the code on a tiny random model (results mean nothing)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from modeltrace.testing import tiny_lens
        model = tiny_lens().model
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    model.set_use_attn_result(True)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    results = []
    for prompt, right, rival in CASES:
        toks = model.to_tokens(prompt)
        st = model.to_str_tokens(prompt)
        r, w = model.to_single_token(right), model.to_single_token(rival)
        with torch.no_grad():
            logits, cache = model.run_with_cache(toks)
            probs = logits[0, -1].softmax(-1)
            top = [(model.tokenizer.decode([int(i)]), round(float(p), 4)) for p, i in zip(*probs.topk(5))]

            # 1. logit lens
            acc, labels = cache.accumulated_resid(layer=None, incl_mid=False, pos_slice=-1, apply_ln=True, return_labels=True)
            lens_logits = acc[:, 0] @ model.W_U + model.b_U
            lens_probs = lens_logits.softmax(-1)
            lens = [{"layer": lab, "p_right": round(float(lp[r]), 4), "p_rival": round(float(lp[w]), 4),
                     "rank_right": int((lp > lp[r]).sum()) + 1, "top": model.tokenizer.decode([int(lp.argmax())])}
                    for lab, lp in zip(labels, lens_probs)]

            # 2. direct logit attribution onto (right - rival)
            direction = model.W_U[:, r] - model.W_U[:, w]
            heads, hl = cache.stack_head_results(layer=-1, pos_slice=-1, apply_ln=True, return_labels=True)
            mlps, ml = cache.decompose_resid(layer=-1, mode="mlp", pos_slice=-1, apply_ln=True, return_labels=True)
            comp = [(lab, float(v @ direction)) for lab, v in zip(hl, heads[:, 0])]
            comp += [(lab, float(v @ direction)) for lab, v in zip(ml, mlps[:, 0]) if "mlp" in lab or "embed" in lab]
            comp.sort(key=lambda x: -abs(x[1]))
            total = float(logits[0, -1, r] - logits[0, -1, w])

            # 3. attention from the last token to the landmark (the tokens before " is")
            is_at = next(i for i, t in enumerate(st) if t == " is")
            landmark = list(range(1, is_at))
            att = {}
            for lab, _ in [c for c in comp if c[0].startswith("L") and "H" in c[0]][:6]:
                L, H = (int(x) for x in lab[1:].split("H"))
                pat = cache[f"blocks.{L}.attn.hook_pattern"][0, H, -1]
                att[lab] = {"to_landmark": round(float(pat[landmark].sum()), 3), "to_bos": round(float(pat[0]), 3),
                            "strongest": st[int(pat.argmax())]}
        first_layer = next((x["layer"] for x in lens if x["rank_right"] <= 5), None)
        results.append({"prompt": prompt, "right": right, "rival": rival, "top": top,
                        "p_right": round(float(probs[r]), 4), "p_rival": round(float(probs[w]), 4),
                        "logit_diff": round(total, 3), "logit_lens": lens, "first_layer_in_top5": first_layer,
                        "components": [(lab, round(v, 3)) for lab, v in comp[:12]], "attention": att})
        print(f"{prompt!r}: {right!r} {float(probs[r]):.3f} vs {rival!r} {float(probs[w]):.3f}; "
              f"in top 5 from {first_layer}; biggest pushes {comp[:3]}", flush=True)

    meta = {"model": "tiny (code check only)" if a.tiny else "gpt2-small", "torch": torch.__version__,
            "machine": platform.machine(), "python": platform.python_version(), "seconds": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "results": results}, open(out / "results.json", "w"), indent=2)

    L = [f"# City recall: {meta['model']}", "",
         "For each landmark prompt: the model's answer, the layer where the right city first enters the top 5 (logit lens), "
         "and the parts of the model that push the right city over its rival most (direct logit attribution). Component "
         "names: `L9H6` is layer 9, head 6; `9_mlp_out` is layer 9's MLP. Positive pushes the right city, negative the rival.", "",
         "## Summary", "",
         "| Prompt | Right vs rival (probability) | Model's top 3 | Right city in top 5 from | Biggest pushes (logit difference) |",
         "|---|---|---|---|---|"]
    for r in results:
        pushes = "<br>".join(f"{lab} {v:+.2f}" for lab, v in r["components"][:4])
        L.append(f"| {r['prompt']} | {r['right']!r} {r['p_right']} vs {r['rival']!r} {r['p_rival']} | "
                 f"{', '.join(f'{t!r}' for t, _ in r['top'][:3])} | {r['first_layer_in_top5'] or 'never'} | {pushes} |")
    for r in results:
        L += ["", f"## {r['prompt']} → {r['right']!r} vs {r['rival']!r}", "",
              f"Logit difference at the output: {r['logit_diff']:+.2f}.", "",
              "Logit lens (the residual stream read as the answer at each layer):", "",
              "| Layer | p(right) | rank of right | p(rival) | top token there |", "|---|---|---|---|---|"]
        for x in r["logit_lens"]:
            L.append(f"| {x['layer']} | {x['p_right']} | {x['rank_right']} | {x['p_rival']} | {x['top']!r} |")
        L += ["", "Biggest direct pushes, and where those heads look from the last token:", "",
              "| Component | Push (right − rival) | Attention to the landmark | Strongest attention to |", "|---|---|---|---|"]
        for lab, v in r["components"]:
            at = r["attention"].get(lab)
            L.append(f"| {lab} | {v:+.3f} | {at['to_landmark'] if at else ''} | {repr(at['strongest']) if at else ''} |")
    L += ["", "## Caveats", "",
          "- Direct logit attribution counts only what a part writes straight into the output. A part that helps by "
          "feeding later layers shows up there, not here.",
          "- The logit lens is rough in early layers of GPT-2; treat early-layer readings as noisy.",
          "- Only the first token of a city is compared (' San' for San Francisco, ' New' for New York).", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text()[:3000])


if __name__ == "__main__":
    main()
