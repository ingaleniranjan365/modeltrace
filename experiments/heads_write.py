"""Heads 9.8 and 8.11 in GPT-2 small, a second look: gentler ablation, and what they write.

The first test zeroed heads, which is harsh. Here:
1. Mean-ablation: replace a head's output with its average output over a reference set of prompts (at every
   position), for 9.8 and 8.11, with name movers 9.9 and 9.6 and two random layer-9 heads as comparisons.
2. What they write: project each head's output at the last token onto the vocabulary and list the tokens it promotes
   most, on landmark prompts and on IOI prompts.

Model only. Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from head_9_8 import IOI_TEMPLATES, LANDMARKS, NAMES  # noqa: E402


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
        heads = ["1.0", "2.1", "2.0", "1.1", "1.2", "1.3"]
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
        heads = ["9.8", "8.11", "9.9", "9.6", "9.2", "9.5"]
    model.set_use_attn_result(True)

    def single(*toks):
        try:
            return all(model.to_single_token(t) is not None for t in toks)
        except Exception:  # noqa: BLE001
            return False
    landmarks = [c for c in LANDMARKS if single(c[1], c[2])]
    rng = random.Random(1)
    ioi = []
    for tpl in IOI_TEMPLATES:
        for _ in range(4):
            A, B = rng.sample(NAMES, 2)
            ioi.append((tpl.format(A=A, B=B), A, B))
    tasks = {"landmark": landmarks, "ioi": ioi}
    reference = [p for p, _, _ in landmarks + ioi]

    # the mean output of each head over the reference prompts (all positions)
    means = {}
    for h in heads:
        L, H = (int(x) for x in h.split("."))
        acc, n = None, 0
        for p in reference:
            with torch.no_grad():
                _, cache = model.run_with_cache(model.to_tokens(p), names_filter=lambda nm, L=L: nm == f"blocks.{L}.attn.hook_z")
            z = cache[f"blocks.{L}.attn.hook_z"][0, :, H]  # [pos, d_head]
            acc = z.sum(0) if acc is None else acc + z.sum(0)
            n += z.shape[0]
        means[h] = acc / n

    def ld(prompt, right, wrong, hooks=()):
        with torch.no_grad():
            lg = model.run_with_hooks(model.to_tokens(prompt), fwd_hooks=list(hooks))
        return float(lg[0, -1, model.to_single_token(right)] - lg[0, -1, model.to_single_token(wrong)])

    base = {k: [ld(*c) for c in v] for k, v in tasks.items()}
    effect = {}
    for h in heads:
        L, H = (int(x) for x in h.split("."))

        def hook(z, hook, H=H, m=means[h]):
            z = z.clone()
            z[:, :, H] = m
            return z
        hk = [(f"blocks.{L}.attn.hook_z", hook)]
        effect[h] = {k: sum(ld(*c, hooks=hk) - b for c, b in zip(v, base[k])) / len(v) for k, v in tasks.items()}
        print(f"{h}: landmarks {effect[h]['landmark']:+.3f}, ioi {effect[h]['ioi']:+.3f}", flush=True)

    # what each head writes at the last token: its output projected onto the vocabulary (through the final layer norm)
    writes = {}
    for h in heads[:2]:
        L, H = (int(x) for x in h.split("."))
        rows = []
        for (p, right, wrong) in landmarks[:6] + [(q, A, B) for q, A, B in ioi[:4]]:
            with torch.no_grad():
                _, cache = model.run_with_cache(model.to_tokens(p))
                res = cache[f"blocks.{L}.attn.hook_result"][0, -1, H]
                scale = cache["ln_final.hook_scale"][0, -1]
                logits = (res / scale) @ model.W_U
                top = [model.tokenizer.decode([int(i)]) for i in logits.topk(8).indices]
                r_rank = int((logits > logits[model.to_single_token(right)]).sum()) + 1
                w_rank = int((logits > logits[model.to_single_token(wrong)]).sum()) + 1
            rows.append({"prompt": p, "right": right, "wrong": wrong, "top_tokens": top,
                         "rank_right": r_rank, "rank_wrong": w_rank})
        writes[h] = rows

    meta = {"model": "tiny (code check only)" if a.tiny else "gpt2-small", "torch": torch.__version__,
            "machine": platform.machine(), "python": platform.python_version(), "seconds": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "baseline": base, "mean_ablation": effect, "writes": writes}, open(out / "results.json", "w"),
              indent=2)
    Lines = [f"# Heads {heads[0]} and {heads[1]}: mean-ablation and what they write ({meta['model']})", "",
             "## 1. Mean-ablation (output replaced by its average)", "",
             "Change in the logit difference, right − rival, averaged over prompts. Negative: the head was helping the right "
             f"answer. Baselines: landmarks {sum(base['landmark']) / len(base['landmark']):+.2f} ({len(landmarks)} prompts), "
             f"IOI {sum(base['ioi']) / len(base['ioi']):+.2f} ({len(ioi)} prompts).", "",
             "| Head | Landmarks | IOI | Note |", "|---|---|---|---|"]
    notes = {heads[0]: "candidate", heads[1]: "candidate", heads[2]: "name mover (paper)", heads[3]: "name mover (paper)",
             heads[4]: "comparison", heads[5]: "comparison"}
    for h in heads:
        Lines.append(f"| {h} | {effect[h]['landmark']:+.3f} | {effect[h]['ioi']:+.3f} | {notes[h]} |")
    Lines += ["", "## 2. What the candidates write at the last token", "",
              "The head's output read straight through the unembedding: the tokens it pushes up most, and where the right "
              "and the wrong answer rank among all 50,257 tokens.", ""]
    for h, rows in writes.items():
        Lines += [f"### {h}", "", "| Prompt | Top tokens it writes | Rank of right | Rank of wrong |", "|---|---|---|---|"]
        for r in rows:
            Lines.append(f"| {r['prompt']} → {r['right']!r} / {r['wrong']!r} | {', '.join(repr(t) for t in r['top_tokens'])} | "
                         f"{r['rank_right']} | {r['rank_wrong']} |")
        Lines.append("")
    Lines += ["## Caveats", "",
              "- The reference mean mixes landmark and IOI prompts; a different reference set gives a different mean.",
              "- Reading a head's output straight through the unembedding ignores what later layers do with it.",
              "- Small prompt sets.", ""]
    (out / "RESULTS.md").write_text("\n".join(Lines))
    print((out / "RESULTS.md").read_text()[:2000])


if __name__ == "__main__":
    main()
