"""Indirect object identification (IOI) on GPT-2 small, by patching: the standard causal test, checked against the
published circuit (Wang et al. 2022, "Interpretability in the Wild").

Clean prompt:     "When Mary and John went to the store, John gave a drink to"  -> " Mary"
Corrupted prompt: "When Kate and Paul went to the store, Mark gave a drink to"  (three new names: no right answer)
Metric: logit(" Mary") - logit(" John") at the last position.

1. Residual stream: copy the clean residual stream at one layer and one position into the corrupted run. Shows where
   the information sits, layer by layer: at the repeated name (S2) early, at the last token (END) late.
2. Heads: copy one attention head's clean output into the corrupted run. The heads that restore the most are compared
   with the paper's circuit.
3. Attention: where the top heads look from the last token. The paper's name movers look at the indirect object.

Needs only the model (no SAEs). Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

from modeltrace import core

TEMPLATES = [
    "When{A} and{B} went to the store,{S} gave a drink to",
    "When{A} and{B} went to the park,{S} gave a ball to",
    "After{A} and{B} went to the office,{S} gave a book to",
    "While{A} and{B} were working at the house,{S} gave a key to",
]
NAMES = [" Mary", " John", " Tom", " James", " Dan", " Sarah", " Paul", " Kate", " Mark", " Anna", " Lisa", " David",
         " Emma", " Peter", " Jack", " Alice"]
# The paper's circuit for GPT-2 small (layer.head), by role.
KNOWN = {
    "name mover": ["9.6", "9.9", "10.0"],
    "backup name mover": ["10.10", "10.6", "10.2", "10.1", "11.2", "9.7", "9.0", "11.9"],
    "negative name mover": ["10.7", "11.10"],
    "S-inhibition": ["7.3", "7.9", "8.6", "8.10"],
    "induction": ["5.5", "6.9", "5.8", "5.9"],
    "duplicate token": ["0.1", "3.0", "0.10"],
    "previous token": ["2.2", "4.11"],
}
ROLE = {h: role for role, hs in KNOWN.items() for h in hs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=6, help="name pairs per template")
    ap.add_argument("--corruption", choices=["abc", "s2"], default="abc",
                    help="abc: three new names (no right answer); s2: only the repeated name changes, to the other "
                         "name, so the right answer flips and every other token stays the same")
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
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    names = []
    for n in NAMES:
        try:
            model.to_single_token(n)
            names.append(n)
        except Exception:  # noqa: BLE001 - a name that's more than one token can't be swapped in place
            print(f"skipping {n!r}: not a single token", flush=True)
    rng = random.Random(0)
    prompts = []
    for tpl in TEMPLATES:
        for _ in range(a.pairs):
            A, B, C, D, E = rng.sample(names, 5)
            clean = tpl.format(A=A, B=B, S=B)
            corrupt = tpl.format(A=C, B=D, S=E) if a.corruption == "abc" else tpl.format(A=A, B=B, S=A)
            ct, kt = model.to_tokens(clean), model.to_tokens(corrupt)
            if ct.shape != kt.shape:
                continue
            st = model.to_str_tokens(clean)
            pos = {"A (first name)": st.index(A), "B (second name)": st.index(B),
                   "S2 (name repeated)": len(st) - 1 - st[::-1].index(B), "END (last token)": len(st) - 1}
            prompts.append({"clean": clean, "corrupt": corrupt, "A": A, "B": B, "ct": ct, "kt": kt, "pos": pos})
    print(f"{len(prompts)} prompt pairs", flush=True)

    rows, heads, acc = [], [], 0
    resid = {}
    for i, p in enumerate(prompts):
        right, wrong = model.to_single_token(p["A"]), model.to_single_token(p["B"])
        with torch.no_grad():
            logits = model(p["ct"])
        acc += int(int(logits[0, -1].argmax()) == right)
        r = core.patch_residual(model, p["ct"], p["kt"], right, wrong, p["pos"])
        h = core.patch_heads(model, p["ct"], p["kt"], right, wrong)
        rows.append({"clean": p["clean"], "corrupt": p["corrupt"], "logit_diff_clean": round(r["clean"], 3),
                     "logit_diff_corrupt": round(r["corrupt"], 3)})
        for L, by in r["recovery"].items():
            for k, v in by.items():
                resid.setdefault(L, {}).setdefault(k, []).append(v)
        heads.append(h["recovery"])
        print(f"[{i + 1}/{len(prompts)}] {p['clean']!r}: logit diff {r['clean']:.2f} (corrupted {r['corrupt']:.2f})", flush=True)

    mean_heads = torch.stack(heads).mean(0)
    flat = [(f"{L}.{h}", float(mean_heads[L, h])) for L in range(mean_heads.shape[0]) for h in range(mean_heads.shape[1])]
    top_pos = sorted(flat, key=lambda x: -x[1])[:12]
    top_neg = sorted(flat, key=lambda x: x[1])[:5]

    # where the top heads look from the last token, averaged over the clean prompts
    attn = {}
    for name, _ in top_pos[:6] + top_neg[:2]:
        L, h = (int(x) for x in name.split("."))
        vals = [core.attention_to(model, p["ct"], L, h, {"A (indirect object)": p["pos"]["A (first name)"],
                                                         "B (subject)": p["pos"]["B (second name)"],
                                                         "S2": p["pos"]["S2 (name repeated)"]}) for p in prompts]
        attn[name] = {k: sum(v[k] for v in vals) / len(vals) for k in vals[0]}

    n = len(prompts)
    meta = {"model": "tiny (code check only)" if a.tiny else "gpt2-small", "corruption": a.corruption, "torch": torch.__version__,
            "machine": platform.machine(), "python": platform.python_version(), "pairs": n,
            "seconds": round(time.time() - t0, 1)}
    mean_clean = sum(r["logit_diff_clean"] for r in rows) / n
    mean_corrupt = sum(r["logit_diff_corrupt"] for r in rows) / n
    resid_mean = {L: {k: sum(v) / len(v) for k, v in by.items()} for L, by in resid.items()}
    json.dump({"meta": meta, "accuracy": acc / n, "logit_diff_clean": mean_clean, "logit_diff_corrupt": mean_corrupt,
               "residual_recovery": resid_mean, "head_recovery": mean_heads.tolist(), "top_heads": top_pos,
               "most_negative_heads": top_neg, "attention": attn, "prompts": rows},
              open(out / "results.json", "w"), indent=2)

    known_top = [h for h, _ in top_pos if h in ROLE]
    L = [f"# Indirect object identification by patching: {meta['model']}, {a.corruption} corruption", "",
         f"{n} clean/corrupted prompt pairs from {len(TEMPLATES)} templates. Example:", "",
         f"- clean: `{prompts[0]['clean']}` → the right answer is `{prompts[0]['A']}`, the wrong one `{prompts[0]['B']}`",
         f"- corrupted: `{prompts[0]['corrupt']}` " + ("(new names, so there's no right answer)" if a.corruption == "abc" else
                                                         "(only the repeated name changed, so the other name is now right)"), "",
         "**Metric:** the logit of the right name minus the logit of the wrong name, at the last token.", "",
         f"**Baseline:** the model picks the right name as its top token on {acc}/{n} clean prompts. The logit difference "
         f"is {mean_clean:.2f} on clean prompts and {mean_corrupt:.2f} on corrupted ones. \"Recovery\" below is the "
         "share of that gap restored by copying one piece of the clean run into the corrupted run: 1.0 is all of it, "
         "0 is none, negative means it pushed the wrong way.", "",
         "## 1. Where the information is: the residual stream, by layer and position", "",
         "| Layer | " + " | ".join(next(iter(resid_mean.values())).keys()) + " |",
         "|---|" + "---|" * len(next(iter(resid_mean.values()))), ]
    for layer, by in resid_mean.items():
        L.append(f"| {layer} | " + " | ".join(f"{v:.2f}" for v in by.values()) + " |")
    L += ["", "The published finding: early layers carry the answer at S2 (the repeated name), and from around layer 8 to"
          " 9 it has moved to END (the last token), where the name movers copy the indirect object's name.", "",
          "## 2. Which heads matter: patching one attention head at a time", "",
          "| Head (layer.head) | Recovery | Role in the published circuit |", "|---|---|---|"]
    for h, v in top_pos:
        L.append(f"| {h} | {v:.3f} | {ROLE.get(h, '—')} |")
    L += ["", "Most negative (copying them in pushes towards the wrong name):", "", "| Head | Recovery | Role |", "|---|---|---|"]
    for h, v in top_neg:
        L.append(f"| {h} | {v:.3f} | {ROLE.get(h, '—')} |")
    L += ["", f"{len(known_top)} of the top {len(top_pos)} heads are in the published circuit.", "",
          "## 3. Where the top heads look from the last token (attention, averaged over clean prompts)", "",
          "| Head | to A (indirect object) | to B (subject) | to S2 |", "|---|---|---|---|"]
    for h, d in attn.items():
        L.append(f"| {h} | {d['A (indirect object)']:.2f} | {d['B (subject)']:.2f} | {d['S2']:.2f} |")
    L += ["", "Name movers should look mostly at A, the name they copy. Negative name movers also look at A but push "
          "against it.", "", "## Caveats", "",
          "- Patching one head at a time misses heads that only matter together, and backup heads that take over when "
          "others are removed (the paper found both).",
          ("- The corrupted prompts change all three names, so patching at the first two names also swaps the names "
           "themselves; read those two columns with care. The paper uses several corruptions." if a.corruption == "abc" else
           "- Only the repeated name differs between the two prompts, so patching at the first two names can only "
           "matter from layer 1 on, once attention has mixed information in."),
          f"- {n} prompt pairs from {len(TEMPLATES)} templates is small; the paper used hundreds.", ""]
    (out / "RESULTS.md").write_text("\n".join(L))
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
