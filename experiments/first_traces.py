"""First real traces: GPT-2 small with its open residual-stream SAEs, on prompts it answers reliably.

For each prompt: trace every layer, label the top features from Neuronpedia (hypotheses), then switch off the five
features that pushed the answer most and compare with switching off five random active features at the same layers.
Writes results.json and RESULTS.md to --out.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

from modeltrace import core, export

PROMPTS = [
    ("The Eiffel Tower is in the city of", " Paris"),
    ("When Mary and John went to the store, John gave a drink to", " Mary"),
    ("The capital of Japan is", " Tokyo"),
    ("1, 2, 3, 4,", " 5"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="gpt2-small")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    lens = core.load(a.preset)
    print(f"loaded {a.preset} and {len(lens.saes)} SAEs in {time.time() - t0:.0f}s", flush=True)
    results = []
    for prompt, expected in PROMPTS:
        t1 = time.time()
        tr = core.trace(lens, prompt, top_k=8)
        export.add_labels(tr, a.preset)
        top = [f for f in tr.top(a.top, by="attribution") if f.attribution > 0]
        proof = core.prove(lens, prompt, top, controls=10)
        results.append({"prompt": prompt, "expected": expected, "predicted": tr.prediction[0][0],
                        "prediction": tr.prediction, "trace": export.to_dict(tr), "proof": proof,
                        "top_features": [{**vars(f), "key": f.key()} for f in top], "seconds": round(time.time() - t1, 1)})
        print(f"{prompt!r}: predicted {tr.prediction[0]!r}; {proof['verdict']} "
              f"(p {proof['probability_before']} -> {proof['probability_after']}, random {proof['control_drop_mean']})", flush=True)
    meta = {"preset": a.preset, "torch": torch.__version__, "machine": platform.machine(), "python": platform.python_version(),
            "load_seconds": round(time.time() - t0, 1)}
    (out / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, default=str))
    lines = [f"# First traces: {a.preset}", "",
             "Feature labels are Neuronpedia's generated explanations: hypotheses. The proof switches the top features off",
             f"and compares with switching off as many random active features (10 controls).", "",
             "| Prompt | Predicted | Top features (layer:id, label) | p before -> after | random drop | Verdict |",
             "|---|---|---|---|---|---|"]
    for r in results:
        feats = "<br>".join(f"{f['key']} {(f['label'] or '')[:60]}" for f in r["top_features"])
        p = r["proof"]
        lines.append(f"| {r['prompt']} | {r['predicted']!r} ({r['prediction'][0][1]}) | {feats} | "
                     f"{p['probability_before']} -> {p['probability_after']} | {p['control_drop_mean']} | {p['verdict'].split(':')[0]} |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
