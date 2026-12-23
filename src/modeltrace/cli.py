"""modeltrace trace "The Eiffel Tower is in"      # what fired, layer by layer, and what pushed the prediction
modeltrace prove "The Eiffel Tower is in" --top 5   # switch the top features off: does the prediction drop?"""
from __future__ import annotations

import argparse
import json
import sys

from . import core, export


def _layers(s: str | None):
    return [int(x) for x in s.split(",")] if s else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="modeltrace", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("trace", "prove"):
        p = sub.add_parser(name)
        p.add_argument("prompt")
        p.add_argument("--preset", default="gpt2-small", choices=sorted(core.PRESETS))
        p.add_argument("--layers", help="comma-separated layers to read (default: all the preset has SAEs for)")
        p.add_argument("--target", help="the next token to explain (default: the model's top prediction)")
        p.add_argument("--top", type=int, default=8, help="features per layer (trace) or in total (prove)")
        p.add_argument("--offline", action="store_true", help="no Neuronpedia labels except cached ones")
    sub.choices["trace"].add_argument("--otlp", help="also send the trace to this OTLP endpoint, e.g. http://localhost:4318")
    sub.choices["prove"].add_argument("--features", help="L:id,L:id to switch off (default: the trace's top by attribution)")
    a = ap.parse_args(argv)

    lens = core.load(a.preset, _layers(a.layers))
    t = core.trace(lens, a.prompt, top_k=a.top, target=a.target)
    export.add_labels(t, a.preset, a.offline)
    if a.cmd == "trace":
        out = export.to_dict(t)
        if a.otlp:
            out["otel_trace_id"] = export.to_otel(t, a.otlp, model=a.preset)
        json.dump(out, sys.stdout, indent=2, default=str)
        print()
        return 0
    if a.features:
        feats = [core.Feature(int(k.split(":")[0].lstrip("L")), int(k.split(":")[1]), 0.0, 0.0) for k in a.features.split(",")]
    else:
        feats = [f for f in t.top(a.top, by="attribution") if f.attribution > 0]
    res = core.prove(lens, a.prompt, feats, target=a.target)
    res["labels"] = {f.key(): f.label for f in t.top(10_000) if f.key() in res["features"]}
    json.dump(res, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
