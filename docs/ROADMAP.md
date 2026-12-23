# Roadmap

modeltrace started on 23 Dec 2026. This page says what it's for, what exists, and what's next. Results, including
negative ones, will go in `RESULTS.md` with dates.

## Goal

Make what happens inside a language model as easy to inspect as a request in a distributed system:
- a trace per prompt;
- in the tools engineers already use (OpenTelemetry, Jaeger, Grafana);
- with causal proof of what mattered;
- on a laptop.

## Now

- `trace`: SAE features per layer, ranked by activation and by attribution, with Neuronpedia labels as hypotheses.
- `prove`: switch features off and compare with random controls.
- OpenTelemetry export (one span per layer) and JSON.
- Presets: GPT-2 small (`gpt2-small-res-jb` SAEs) and Gemma 2 2B (Gemma Scope).

## Next

1. **First results on GPT-2 small:** known cases (factual recall; the indirect-object task), checked against what the
   literature reports.
2. **Patching across prompts** (clean vs corrupted), next to feature ablation.
3. **Many-prompt views:** feature activity as metrics, with a Grafana dashboard.
4. **OpenTelemetry conventions for model internals:** a written proposal for attribute names, like the GenAI
   conventions for model calls.
5. **Release 0.1 on PyPI.**

## Then: two research directions

- **Software as a model.** Train small models to imitate pieces of real software, such as a key-value store's lookup
  or a pipeline transform, with the code as the judge. Use traces to check whether the model learned the rule or a
  shortcut. Precedent: learned index structures (Kraska et al., 2018) and Bourbon, a learned index for LSM trees
  (OSDI 2020).
- **Physics.** Models trained on simulated systems, such as orbits, can predict well without learning the law (Vafa et
  al., 2025), and the right inductive biases help (Liu et al., 2026). The aim: reproduce that at laptop scale and use
  traces and interventions to test whether a law is present.

## Principles

- Observe first.
- Read-only by default.
- Prove with an intervention and a control.
- Label hypotheses as hypotheses.
- Same pinned versions everywhere.
- No paid compute.
- Report what didn't work.
