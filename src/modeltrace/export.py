"""Feature labels from Neuronpedia, and a trace as OpenTelemetry spans or JSON.

Labels are Neuronpedia's automatically generated explanations of what a feature fires on. They're hypotheses: a trace
says so, and `prove` is what tests one.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .core import PRESETS, Trace

CACHE = Path(os.environ.get("MODELTRACE_CACHE") or Path.home() / ".cache" / "modeltrace")


def label(preset: str, layer: int, index: int, offline: bool = False) -> str | None:
    """Neuronpedia's top explanation for a feature, cached on disk. None if there is none or it can't be reached."""
    if preset not in PRESETS:
        return None
    model_id, sae_set = PRESETS[preset]["neuronpedia"]
    key = f"{model_id}/{sae_set.format(layer=layer)}/{index}"
    path = CACHE / "labels.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    if key in cache:
        return cache[key]
    if offline:
        return None
    import httpx
    try:
        r = httpx.get(f"https://www.neuronpedia.org/api/feature/{key}", timeout=20)
        exps = r.json().get("explanations") or [] if r.status_code == 200 else []
        text = (exps[0].get("description") or "").strip() if exps else None
    except (httpx.HTTPError, ValueError):
        return None
    cache[key] = text
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=0))
    return text


def add_labels(t: Trace, preset: str, offline: bool = False) -> Trace:
    for L in t.layers:
        for f in L["features"]:
            f.label = label(preset, f.layer, f.id, offline)
    return t


def to_dict(t: Trace) -> dict:
    return {
        "prompt": t.prompt, "tokens": t.tokens, "prediction": t.prediction, "target": t.target,
        "note": "feature labels are Neuronpedia's generated explanations: hypotheses until `prove` tests them",
        "layers": [{**{k: v for k, v in L.items() if k != "features"},
                    "features": [vars(f) for f in L["features"]]} for L in t.layers],
    }


def to_otel(t: Trace, endpoint: str = "http://localhost:4318", service: str = "modeltrace", model: str = "") -> str:
    """One trace per prompt: a root span for the forward pass and a child span per layer, with that layer's features
    as attributes and one event per feature. Returns the trace id (hex), to find it in Jaeger or Grafana."""
    from opentelemetry import trace as ot
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service, "modeltrace.model": model}))
    provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")))
    tracer = provider.get_tracer("modeltrace")
    now = time.time_ns()
    with tracer.start_as_current_span("forward", start_time=now) as root:
        root.set_attribute("modeltrace.prompt", t.prompt)
        root.set_attribute("modeltrace.target", t.target)
        root.set_attribute("modeltrace.prediction", [f"{tok!r} {p}" for tok, p in t.prediction])
        for i, L in enumerate(t.layers):
            with tracer.start_as_current_span(f"layer {L['layer']}", start_time=now + i * 1000) as s:
                s.set_attribute("modeltrace.layer", L["layer"])
                s.set_attribute("modeltrace.hook", L["hook"])
                s.set_attribute("modeltrace.active_features", L["active"])
                s.set_attribute("modeltrace.unexplained_variance", L["unexplained_variance"])
                s.set_attribute("modeltrace.features", [
                    f"{f.key()} act={f.activation} attr={f.attribution}" + (f" | {f.label}" if f.label else "")
                    for f in L["features"]])
                for f in L["features"]:
                    s.add_event(f.key(), {"activation": f.activation, "attribution": f.attribution,
                                          "label": f.label or "", "label_is": "hypothesis"})
        tid = format(root.get_span_context().trace_id, "032x")
    provider.shutdown()
    return tid
