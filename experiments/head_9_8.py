"""Head 9.8 in GPT-2 small: one head showing up in two places.

- In the indirect-object task, patching 9.8 pushed towards the wrong name (−57% recovery), and it looks at the subject.
  It isn't in the published circuit.
- In city recall, from the last token it looks at the landmark (65 to 92% of its attention) and pushes the right city
  directly: Colosseum → Rome +0.72, Kremlin → Moscow +1.17, Acropolis → Athens +0.42 (but Eiffel → Paris −0.18).

Hypothesis: 9.8 copies an entity's associated name from where it looks (a "mover" for attended entities), which helps
on landmarks and hurts on IOI when it looks at the subject. Test: switch off each head in layers 8 to 10, one at a
time (zero its output at every position), and measure the change in the right-vs-rival logit difference on both
tasks. If the hypothesis holds, removing 9.8 should hurt landmark prompts more than most heads, and help IOI.

Model only (no SAEs). Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch

LANDMARKS = [
    ("The Eiffel Tower is in the city of", " Paris", " London"),
    ("The Colosseum is in the city of", " Rome", " London"),
    ("The Brandenburg Gate is in the city of", " Berlin", " Cologne"),
    ("The Sydney Opera House is in the city of", " Sydney", " Melbourne"),
    ("The Golden Gate Bridge is in the city of", " San", " Oakland"),
    ("Times Square is in the city of", " New", " Los"),
    ("The Kremlin is in the city of", " Moscow", " Sochi"),
    ("The Acropolis is in the city of", " Athens", " London"),
    ("The Louvre is in the city of", " Paris", " London"),
    ("The Vatican is in the city of", " Rome", " London"),
    ("The Forbidden City is in the city of", " Beijing", " Shanghai"),
    ("Buckingham Palace is in the city of", " London", " Paris"),
]
IOI_TEMPLATES = [
    "When{A} and{B} went to the store,{B} gave a drink to",
    "When{A} and{B} went to the park,{B} gave a ball to",
    "After{A} and{B} went to the office,{B} gave a book to",
    "While{A} and{B} were working at the house,{B} gave a key to",
]
NAMES = [" Mary", " John", " Tom", " James", " Dan", " Sarah", " Paul", " Kate", " Mark", " Anna", " Lisa", " David"]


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
        layers = [0, 1, 2]
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
        layers = [8, 9, 10]
    H = model.cfg.n_heads

    rng = random.Random(0)
    ioi = []
    for tpl in IOI_TEMPLATES:
        for _ in range(4):
            A, B = rng.sample(NAMES, 2)
            ioi.append((tpl.format(A=A, B=B), A, B))
    def single(*toks):
        try:
            return all(model.to_single_token(t) is not None for t in toks)
        except Exception:  # noqa: BLE001 - a city that's more than one token can't be scored by one logit
            return False
    landmarks = [c for c in LANDMARKS if single(c[1], c[2])]
    tasks = {"landmark": landmarks, "ioi": ioi}

    def ld(prompt, right, wrong, hooks=()):
        with torch.no_grad():
            lg = model.run_with_hooks(model.to_tokens(prompt), fwd_hooks=list(hooks))
        return float(lg[0, -1, model.to_single_token(right)] - lg[0, -1, model.to_single_token(wrong)])

    base = {k: [ld(*c) for c in v] for k, v in tasks.items()}
    effect = {}
    for L in layers:
        for h in range(H):
            def hook(z, hook, h=h):
                z = z.clone()
                z[:, :, h] = 0.0
                return z
            hk = [(f"blocks.{L}.attn.hook_z", hook)]
            effect[f"{L}.{h}"] = {k: [ld(*c, hooks=hk) - b for c, b in zip(v, base[k])] for k, v in tasks.items()}
        print(f"layer {L} done ({time.time() - t0:.0f}s)", flush=True)

    mean = {h: {k: sum(v) / len(v) for k, v in e.items()} for h, e in effect.items()}
    rank_land = sorted(mean, key=lambda h: mean[h]["landmark"])  # most negative first = removing hurts most
    target = "1.0" if a.tiny else "9.8"
    meta = {"model": "tiny (code check only)" if a.tiny else "gpt2-small", "torch": torch.__version__,
            "machine": platform.machine(), "python": platform.python_version(), "seconds": round(time.time() - t0, 1)}
    json.dump({"meta": meta, "baseline": base, "effect": effect, "mean": mean}, open(out / "results.json", "w"), indent=2)

    n_heads = len(mean)
    pos = rank_land.index(target) + 1
    ioi_rank = sorted(mean, key=lambda h: -mean[h]["ioi"]).index(target) + 1
    L_ = [f"# Head {target}: {meta['model']}", "",
          "Each head in layers " + ", ".join(map(str, layers)) + " switched off on its own (its output set to zero at every "
          "position). The numbers are the change in the logit difference (right − rival): negative means removing the "
          "head hurt the right answer, positive means it helped.", "",
          f"Baselines: landmark prompts {sum(base['landmark']) / len(base['landmark']):+.2f} on average "
          f"({len(landmarks)} prompts), IOI {sum(base['ioi']) / len(base['ioi']):+.2f} ({len(ioi)} prompts).", "",
          f"**Head {target}:** landmark {mean[target]['landmark']:+.3f} (rank {pos} of {n_heads} for hurting landmarks), "
          f"IOI {mean[target]['ioi']:+.3f} (rank {ioi_rank} of {n_heads} for helping IOI when removed).", "",
          "## Heads whose removal hurts the landmark prompts most", "",
          "| Head | Landmarks | IOI |", "|---|---|---|"]
    for h in rank_land[:10]:
        L_.append(f"| {h}{' ←' if h == target else ''} | {mean[h]['landmark']:+.3f} | {mean[h]['ioi']:+.3f} |")
    L_ += ["", f"## Head {target}, prompt by prompt (landmarks)", "", "| Prompt | Baseline | Change when removed |", "|---|---|---|"]
    for (p, r, w), b, e in zip(landmarks, base["landmark"], effect[target]["landmark"]):
        L_.append(f"| {p} → {r!r} vs {w!r} | {b:+.2f} | {e:+.2f} |")
    L_ += ["", "## All heads", "", "| Head | Landmarks | IOI |", "|---|---|---|"]
    for h in sorted(mean, key=lambda x: tuple(int(i) for i in x.split("."))):
        L_.append(f"| {h} | {mean[h]['landmark']:+.3f} | {mean[h]['ioi']:+.3f} |")
    L_ += ["", "## Caveats", "",
           "- Zero-ablation takes the head further from normal than mean-ablation would; large effects can partly be "
           "off-distribution damage.",
           "- Removing one head lets backup heads compensate, so a small effect doesn't prove a head is unused.",
           "- 12 landmark prompts and 16 IOI prompts.", ""]
    (out / "RESULTS.md").write_text("\n".join(L_))
    print((out / "RESULTS.md").read_text()[:2500])


if __name__ == "__main__":
    main()
