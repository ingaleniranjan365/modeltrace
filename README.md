# modeltrace

![GPT-2 small, every layer and every attention head, real activations](media/gpt2-every-layer.gif)

*GPT-2 small reading "When Mary and John went to the store, John gave a drink to". Each column is one of its 12 layers: the 12 small squares are that layer's 12 attention heads (who each token looks at), the amber band is its MLP neurons firing, and the bottom band is the residual stream. On the right, its answer: " Mary", 68%. Real activations, drawn by [experiments/render_every_layer.py](experiments/render_every_layer.py) from [experiments/export_walkthrough_ioi.py](experiments/export_walkthrough_ioi.py). Full-size still: [media/gpt2-every-layer.png](media/gpt2-every-layer.png).*

**See it:** [GPT-2 changes its mind](https://ingaleniranjan365.github.io/modeltrace/), an animated look inside GPT-2 small as it recalls, then overrides, the Kremlin's city. A 30-second video version: [media/gpt2-changes-its-mind.mp4](media/gpt2-changes-its-mind.mp4).

Observability for what happens inside a language model: for each prompt, a trace of the readable features that fired
at each layer, sent as OpenTelemetry spans, so Jaeger or Grafana can show a forward pass like a request. And a causal
check of what actually mattered.

Status: early (started 23 Dec 2026). Works on GPT-2 small with its open sparse autoencoders, on a laptop CPU.

## What it does

- **Trace.** It runs the prompt once and reads the residual stream at each layer. It splits that into
  sparse-autoencoder (SAE) features and ranks them two ways:
  - **activation:** how strongly each feature fired;
  - **attribution:** how much it pushed the model towards its prediction.

  Each feature gets Neuronpedia's description, marked as a hypothesis.
- **Prove.** It switches the top features off, reruns the prompt, and measures how far the prediction drops. As a
  control, it does the same with as many random active features. A feature only counts as an explanation when
  removing it does clearly more damage than the control.
- **Export.** One OpenTelemetry trace per prompt: a root span for the forward pass and a child span per layer, with
  that layer's features as attributes and events. Or JSON.

```bash
uv sync
uv run modeltrace trace "The Eiffel Tower is in the city of"
uv run modeltrace prove "The Eiffel Tower is in the city of" --top 5
uv run modeltrace trace "The Eiffel Tower is in the city of" --otlp http://localhost:4318   # to Jaeger, Grafana...
```

Models and SAEs download from Hugging Face on first use: GPT-2 small and `gpt2-small-res-jb`, about 2 GB. A
`gemma-2-2b` preset uses Google DeepMind's Gemma Scope SAEs.

## Principles

These carry over from [prodproxy](https://github.com/ingaleniranjan365/prodproxy) and
[otel-attach](https://github.com/ingaleniranjan365/otel-attach):

- **Read-only by default.** Hooks only read. Switching features off happens only in `prove`, and the result says so.
- **Prove, don't assert.** An explanation counts when an intervention backs it, compared with a random control.
- **Honest labels.** Feature names are hypotheses, and every result reports how much of each layer the SAE fails to
  explain (`unexplained_variance`).
- **Runs on a laptop.** Small open models, CPU only.

New to interpretability? [docs/CONCEPTS.md](docs/CONCEPTS.md) explains what a trace shows, for engineers. Plans: [docs/ROADMAP.md](docs/ROADMAP.md).

## Where it's going

1. **Traces and proof** for small open models (this).
2. **Software as a model.** Train a tiny model to imitate a piece of software whose code we have, such as an LSM-tree
   key lookup, and use traces to see whether it learned the real rule or a shortcut. The code is the judge.
3. **Physics.** Models trained on simulated systems, such as orbits, predict well without learning the law. Can
   traces show when the true law is in there?

Built on [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens),
[SAELens](https://github.com/jbloomAus/SAELens) and [Neuronpedia](https://www.neuronpedia.org).
