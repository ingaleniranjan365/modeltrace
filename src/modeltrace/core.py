"""Traces of what happens inside a language model on one prompt, and causal proof of what mattered.

A trace reads the residual stream at each traced layer, splits it into sparse-autoencoder (SAE) features, and ranks
them two ways:
  - activation: how strongly the feature fired;
  - attribution: how much it pushed the model towards its top prediction (activation x gradient of that logit along
    the feature's decoder direction, a first-order estimate).
A feature's label is a hypothesis. `prove` tests it: subtract the features from the residual stream, rerun, and
measure how much the prediction drops, next to a control that removes as many random active features.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

# Presets: an open model and an open SAE release with one residual-stream SAE per layer. `neuronpedia` is where
# feature descriptions live (automatically generated explanations, so hypotheses).
PRESETS = {
    "gpt2-small": {
        "model": "gpt2-small",
        "release": "gpt2-small-res-jb",
        "sae_id": "blocks.{layer}.hook_resid_pre",
        "layers": list(range(12)),
        "neuronpedia": ("gpt2-small", "{layer}-res-jb"),
    },
    "gemma-2-2b": {
        "model": "gemma-2-2b",
        "release": "gemma-scope-2b-pt-res-canonical",
        "sae_id": "layer_{layer}/width_16k/canonical",
        "layers": list(range(26)),
        "neuronpedia": ("gemma-2-2b", "{layer}-gemmascope-res-16k"),
    },
}


@dataclass
class Lens:
    """A model and the SAEs that read its layers: {layer: sae}. Each SAE knows its hook name."""
    model: object
    saes: dict
    preset: str = ""

    def hook(self, layer: int) -> str:
        sae = self.saes[layer]
        meta = getattr(sae.cfg, "metadata", None)
        return getattr(meta, "hook_name", None) or sae.cfg.hook_name


def load(preset: str = "gpt2-small", layers: list[int] | None = None, device: str = "cpu") -> Lens:
    """Download (once) and load a preset's model and SAEs. Needs Hugging Face."""
    from sae_lens import SAE
    from transformer_lens import HookedTransformer
    p = PRESETS[preset]
    model = HookedTransformer.from_pretrained(p["model"], device=device)
    saes = {}
    for layer in layers if layers is not None else p["layers"]:
        got = SAE.from_pretrained(p["release"], p["sae_id"].format(layer=layer), device=device)
        saes[layer] = got[0] if isinstance(got, tuple) else got  # SAELens 5 returns (sae, cfg, sparsity)
    return Lens(model, saes, preset)


@dataclass
class Feature:
    layer: int
    id: int
    activation: float
    attribution: float
    label: str | None = None

    def key(self) -> str:
        return f"L{self.layer}:{self.id}"


@dataclass
class Trace:
    prompt: str
    tokens: list[str]
    prediction: list[tuple[str, float]]           # top next tokens with probabilities
    target: str                                   # the token whose logit attribution is measured
    layers: list[dict] = field(default_factory=list)  # per layer: hook, top features, reconstruction quality

    def top(self, k: int = 10, by: str = "attribution") -> list[Feature]:
        feats = [f for L in self.layers for f in L["features"]]
        return sorted(feats, key=lambda f: -abs(getattr(f, by)))[:k]


def _tokens(lens: Lens, prompt):
    if isinstance(prompt, torch.Tensor):
        toks = prompt if prompt.dim() == 2 else prompt.unsqueeze(0)
        return toks, [str(int(t)) for t in toks[0]]
    toks = lens.model.to_tokens(prompt)
    return toks, lens.model.to_str_tokens(prompt)


def _decode(lens: Lens, token_id: int) -> str:
    tok = getattr(lens.model, "tokenizer", None)
    return tok.decode([token_id]) if tok is not None else str(token_id)


def trace(lens: Lens, prompt, top_k: int = 8, target: str | int | None = None, position: int = -1) -> Trace:
    """Run the prompt once, with every traced layer's residual stream kept for the gradient of the target logit."""
    toks, str_toks = _tokens(lens, prompt)
    kept: dict[int, torch.Tensor] = {}

    def keep(layer):
        def hook(x, hook):
            x.retain_grad()
            kept[layer] = x
            return x
        return hook

    hooks = [(lens.hook(L), keep(L)) for L in lens.saes]
    with torch.enable_grad():
        logits = lens.model.run_with_hooks(toks, fwd_hooks=hooks)
        probs = logits[0, position].softmax(-1)
        top = probs.topk(5)
        if target is None:
            tid = int(top.indices[0])
        elif isinstance(target, int):
            tid = target
        else:
            tid = int(lens.model.to_single_token(target))
        logits[0, position, tid].backward()

    out = Trace(prompt=prompt if isinstance(prompt, str) else " ".join(str_toks), tokens=list(str_toks),
                prediction=[(_decode(lens, int(i)), round(float(p), 4)) for p, i in zip(top.values.detach(), top.indices)],
                target=_decode(lens, tid))
    for L, sae in lens.saes.items():
        x = kept[L][0, position].detach()
        g = kept[L].grad[0, position].detach()
        with torch.no_grad():
            acts = sae.encode(x.unsqueeze(0))[0]
            recon = sae.decode(acts.unsqueeze(0))[0]
            fvu = float(((x - recon) ** 2).sum() / ((x - x.mean()) ** 2).sum().clamp_min(1e-12))
            attr = acts * (sae.W_dec @ g)
        active = int((acts > 0).sum())
        idx = set(acts.topk(min(top_k, acts.numel())).indices.tolist()) | set(attr.abs().topk(min(top_k, attr.numel())).indices.tolist())
        feats = [Feature(L, int(i), round(float(acts[i]), 4), round(float(attr[i]), 4)) for i in idx if acts[i] > 0]
        feats.sort(key=lambda f: -abs(f.attribution))
        out.layers.append({"layer": L, "hook": lens.hook(L), "active": active,
                           "unexplained_variance": round(fvu, 4), "features": feats})
    return out


def _ablate_hooks(lens: Lens, features: list[Feature], position: int):
    by_layer: dict[int, list[int]] = {}
    for f in features:
        by_layer.setdefault(f.layer, []).append(f.id)

    def make(layer, ids):
        sae = lens.saes[layer]

        def hook(x, hook):
            with torch.no_grad():
                acts = sae.encode(x[:, position])
                delta = acts[:, ids] @ sae.W_dec[ids]
            x = x.clone()
            x[:, position] = x[:, position] - delta
            return x
        return hook

    return [(lens.hook(L), make(L, ids)) for L, ids in by_layer.items()]


def _target_prob(lens: Lens, toks, tid: int, hooks, position: int) -> tuple[float, str]:
    with torch.no_grad():
        logits = lens.model.run_with_hooks(toks, fwd_hooks=hooks) if hooks else lens.model(toks)
    p = logits[0, position].softmax(-1)
    return float(p[tid]), _decode(lens, int(p.argmax()))


def prove(lens: Lens, prompt, features: list[Feature], target: str | int | None = None, position: int = -1,
          controls: int = 5, seed: int = 0, control: str = "random") -> dict:
    """Switch the features off (subtract their decoder directions where they fired) and measure what happens to the
    target token's probability, next to `controls` runs that each switch off as many other active features.

    control="random" picks them at random at the same layers. control="matched" picks, for each feature, one of the
    five active features at its layer with the closest activation, so the control removes about as much signal.
    `p_value` is the share of controls that dropped the probability at least as much (with one added to both counts)."""
    toks, _ = _tokens(lens, prompt)
    with torch.no_grad():
        logits = lens.model(toks)
    p0 = logits[0, position].softmax(-1)
    if target is None:
        tid = int(p0.argmax())
    elif isinstance(target, int):
        tid = target
    else:
        tid = int(lens.model.to_single_token(target))
    base = float(p0[tid])
    after, top_after = _target_prob(lens, toks, tid, _ablate_hooks(lens, features, position), position)

    # control: the same number of random active features per layer
    rng = random.Random(seed)
    cache_hooks = {}
    with torch.no_grad():
        _, cache = lens.model.run_with_cache(toks, names_filter=lambda n: n in {lens.hook(L) for L in lens.saes})
    layer_acts = {}
    for L in {f.layer for f in features}:
        with torch.no_grad():
            layer_acts[L] = lens.saes[L].encode(cache[lens.hook(L)][:, position])[0]
        cache_hooks[L] = [int(i) for i in (layer_acts[L] > 0).nonzero().flatten()]
    chosen = {f.key() for f in features}
    ctrl = []
    for _ in range(controls):
        pick = []
        if control == "matched":
            used = set(chosen)
            for f in features:
                pool = [i for i in cache_hooks[f.layer] if f"L{f.layer}:{i}" not in used]
                if not pool:
                    continue
                own = float(layer_acts[f.layer][f.id])
                near = sorted(pool, key=lambda i: abs(float(layer_acts[f.layer][i]) - own))[:5]
                i = rng.choice(near)
                used.add(f"L{f.layer}:{i}")
                pick.append(Feature(f.layer, i, 0.0, 0.0))
        else:
            for L in {f.layer for f in features}:
                n = sum(1 for f in features if f.layer == L)
                pool = [i for i in cache_hooks[L] if f"L{L}:{i}" not in chosen]
                pick += [Feature(L, i, 0.0, 0.0) for i in rng.sample(pool, min(n, len(pool)))]
        ctrl.append(_target_prob(lens, toks, tid, _ablate_hooks(lens, pick, position), position)[0])
    ctrl_drop = sum(base - c for c in ctrl) / len(ctrl) if ctrl else 0.0
    drop = base - after
    p_value = (1 + sum(1 for c in ctrl if base - c >= drop)) / (1 + len(ctrl)) if ctrl else None
    return {
        "target": _decode(lens, tid), "features": [f.key() for f in features],
        "probability_before": round(base, 4), "probability_after": round(after, 4),
        "top_token_after": top_after, "drop": round(drop, 4),
        "control": control, "control_drop_mean": round(ctrl_drop, 4), "controls": len(ctrl),
        "control_drop_max": round(max((base - c for c in ctrl), default=0.0), 4),
        "p_value": round(p_value, 4) if p_value is not None else None,
        "verdict": ("causal: removing these features lowers the prediction much more than removing random ones"
                    if drop > max(0.05, 3 * max(ctrl_drop, 0.0)) else
                    "not shown: the drop is no bigger than removing random active features"),
    }


# Patching: the field's standard causal test. Run a clean prompt and a corrupted one (same length, the key
# information changed), then copy one piece of the clean run into the corrupted run and see how much of the clean
# behaviour comes back, measured as a logit difference between the right answer and a wrong one.

def logit_diff(logits, right: int, wrong: int, position: int = -1) -> float:
    return float(logits[0, position, right] - logits[0, position, wrong])


def patch_residual(model, clean, corrupt, right: int, wrong: int, positions: dict[str, int],
                   layers: list[int] | None = None) -> dict:
    """For each layer and named position, copy the clean residual stream there into the corrupted run.
    Returns {"clean", "corrupt", "recovery": {layer: {name: share of the clean logit difference restored}}}."""
    layers = list(range(model.cfg.n_layers)) if layers is None else layers
    names = {f"blocks.{L}.hook_resid_pre" for L in layers}
    with torch.no_grad():
        clean_logits, cache = model.run_with_cache(clean, names_filter=lambda n: n in names)
        base_clean = logit_diff(clean_logits, right, wrong)
        base_corrupt = logit_diff(model(corrupt), right, wrong)
        span = base_clean - base_corrupt
        out = {}
        for L in layers:
            name = f"blocks.{L}.hook_resid_pre"
            out[L] = {}
            for label, pos in positions.items():
                def hook(x, hook, pos=pos, name=name):
                    x = x.clone()
                    x[:, pos] = cache[name][:, pos]
                    return x
                ld = logit_diff(model.run_with_hooks(corrupt, fwd_hooks=[(name, hook)]), right, wrong)
                out[L][label] = (ld - base_corrupt) / span if abs(span) > 1e-6 else 0.0
    return {"clean": base_clean, "corrupt": base_corrupt, "recovery": out}


def patch_heads(model, clean, corrupt, right: int, wrong: int) -> dict:
    """For each attention head, copy its clean output (at every position) into the corrupted run.
    Returns {"clean", "corrupt", "recovery": tensor [layer, head]}."""
    names = {f"blocks.{L}.attn.hook_z" for L in range(model.cfg.n_layers)}
    with torch.no_grad():
        clean_logits, cache = model.run_with_cache(clean, names_filter=lambda n: n in names)
        base_clean = logit_diff(clean_logits, right, wrong)
        base_corrupt = logit_diff(model(corrupt), right, wrong)
        span = base_clean - base_corrupt
        rec = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)
        for L in range(model.cfg.n_layers):
            name = f"blocks.{L}.attn.hook_z"
            for h in range(model.cfg.n_heads):
                def hook(z, hook, h=h, name=name):
                    z = z.clone()
                    z[:, :, h] = cache[name][:, :, h]
                    return z
                ld = logit_diff(model.run_with_hooks(corrupt, fwd_hooks=[(name, hook)]), right, wrong)
                rec[L, h] = (ld - base_corrupt) / span if abs(span) > 1e-6 else 0.0
    return {"clean": base_clean, "corrupt": base_corrupt, "recovery": rec}


def attention_to(model, toks, layer: int, head: int, to_positions: dict[str, int], from_position: int = -1) -> dict:
    """How much one head at `from_position` attends to each named position."""
    name = f"blocks.{layer}.attn.hook_pattern"
    with torch.no_grad():
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n == name)
    pat = cache[name][0, head, from_position]
    return {k: float(pat[p]) for k, p in to_positions.items()}
