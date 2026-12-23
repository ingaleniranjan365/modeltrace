# What a modeltrace trace shows, for engineers new to interpretability

If you read distributed traces at work, you already have most of the intuition. This page maps it across.

## A forward pass is a request

A language model turns a prompt into a prediction for the next token in one forward pass. That pass goes through the
model's layers in order, like a request going through services.

- **The residual stream** is the request's state as it moves through the layers. It's a vector per token, for example
  768 numbers in GPT-2 small. Each layer reads it and adds its own contribution back.
- **A layer** is an attention block, which moves information between tokens, then an MLP block, which transforms it.
  modeltrace makes one span per layer.

## Why raw numbers aren't enough: superposition

You might expect each of the 768 dimensions, or each neuron, to mean one thing. Usually it doesn't. Models pack far
more concepts than they have dimensions into overlapping directions; the term is **superposition**. So "neuron 412
fired" rarely tells you anything.

## Features: sparse autoencoders

A **sparse autoencoder (SAE)** is a separate small network, trained on a model's activations, that rewrites each
activation as a sum of a few directions out of many thousands. Those directions are **features**, and many of them are
readable: one fires on French place names, another on the end of a list.

- **Activation:** how strongly a feature is present at this token. A trace lists the strongest.
- **Unexplained variance:** the part of the layer's state the SAE doesn't reconstruct. If it's high, the features
  tell only part of the story. Every trace reports it.
- **Labels:** descriptions of what a feature fires on. modeltrace takes them from Neuronpedia, where they are
  generated automatically from examples. **They are hypotheses.**

## Which features mattered: attribution

A feature can fire strongly and still not matter for the answer. **Attribution** estimates each feature's push
towards the predicted token: its activation times how much the prediction changes along its direction (a gradient).
It's a first-order estimate, quick but approximate. That's why there's a proof step.

## Proof: switch it off and see

`prove` removes the chosen features from the residual stream where they fired, reruns the prompt, and measures how
much the predicted token's probability drops. As a control, it does the same with random active features at the same
layers.

- If removing the chosen features hurts the prediction much more than removing random ones, the explanation is
  **causal**.
- If not, the result says **not shown**.

This is the model version of replaying an incident before and after a fix. Researchers call related techniques
**ablation** and **activation patching**.

## What a trace can't tell you

- **Explanations are partial.** SAEs miss part of each activation, and a feature's meaning can be broader or narrower
  than its label.
- **A causal effect on one prompt is not a general rule.** Test many prompts before saying a feature "does" something.
- **Small models are not frontier models.** GPT-2 small is a good place to learn and test methods; findings don't
  automatically transfer.

## Further reading

- ARENA, chapter 1: a free, hands-on curriculum for transformer interpretability.
- Anthropic: *Toy Models of Superposition* (2022), *Towards Monosemanticity* (2023), and the open-source
  circuit-tracing tools (2025), with attribution graphs on Neuronpedia.
- Google DeepMind: *Gemma Scope* (2024), open SAEs for every layer of Gemma 2.
- Heimersheim & Nanda: *How to use and interpret activation patching* (2024).
