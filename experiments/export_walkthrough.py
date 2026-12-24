"""Export every intermediate step of one GPT-2 small forward pass, for a step-by-step 3D walkthrough page.

For the prompt "The Kremlin is in the city of" it saves, per layer: the residual stream in and out, layer-norm scales,
queries, keys and values for every head, attention scores (before softmax) and patterns, each head's output, the MLP's
hidden layer before and after GELU, the MLP's output; then the final layer norm and the top logits. Weights are
summarised (shapes and a few sample rows), not exported. Arrays are float16, base64, row-major, with their shapes.

Writes walkthrough.json (a few MB) and RESULTS.md to --out.
"""
import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
import torch

PROMPT = "The Kremlin is in the city of"


def pack(t) -> dict:
    a = t.detach().float().cpu().numpy().astype(np.float16)
    return {"shape": list(a.shape), "f16": base64.b64encode(a.tobytes()).decode()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--tiny", action="store_true")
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
    model.set_use_attn_result(True)
    toks = model.to_tokens(a.prompt)
    strs = model.to_str_tokens(a.prompt)
    with torch.no_grad():
        logits, cache = model.run_with_cache(toks)
    cfg = model.cfg
    layers = []
    for L in range(cfg.n_layers):
        g = lambda n: cache[f"blocks.{L}.{n}"][0]  # noqa: E731
        layers.append({
            "resid_pre": pack(g("hook_resid_pre")),
            "ln1_scale": pack(g("ln1.hook_scale")),
            "q": pack(g("attn.hook_q")), "k": pack(g("attn.hook_k")), "v": pack(g("attn.hook_v")),
            "scores": pack(cache[f"blocks.{L}.attn.hook_attn_scores"][0]),
            "pattern": pack(cache[f"blocks.{L}.attn.hook_pattern"][0]),
            "z": pack(g("attn.hook_z")),
            "head_out": pack(g("attn.hook_result")),
            "attn_out": pack(g("hook_attn_out")),
            "resid_mid": pack(g("hook_resid_mid")),
            "ln2_scale": pack(g("ln2.hook_scale")),
            "mlp_pre": pack(g("mlp.hook_pre")), "mlp_post": pack(g("mlp.hook_post")),
            "mlp_out": pack(g("hook_mlp_out")),
            "resid_post": pack(g("hook_resid_post")),
        })
    probs = logits[0, -1].softmax(-1)
    top = probs.topk(20)
    dec = lambda i: model.tokenizer.decode([int(i)])  # noqa: E731
    # the logit lens at every layer, for the last position: what the model would say if it stopped there
    lens = []
    for L in range(cfg.n_layers + 1):
        r = cache[f"blocks.{L}.hook_resid_pre"][0, -1] if L < cfg.n_layers else cache[f"blocks.{cfg.n_layers - 1}.hook_resid_post"][0, -1]
        r = model.ln_final(r[None, None])[0, 0]
        p = (r @ model.W_U + model.b_U).softmax(-1)
        tp = p.topk(5)
        lens.append([[dec(i), round(float(v), 4)] for v, i in zip(tp.values, tp.indices)])
    data = {
        "model": "tiny (code check only)" if a.tiny else "gpt2-small", "prompt": a.prompt,
        "tokens": [{"str": s, "id": int(i)} for s, i in zip(strs, toks[0])],
        "cfg": {"n_layers": cfg.n_layers, "n_heads": cfg.n_heads, "d_model": cfg.d_model, "d_head": cfg.d_head,
                "d_mlp": cfg.d_mlp, "d_vocab": cfg.d_vocab, "n_ctx": cfg.n_ctx},
        "embed": pack(cache["hook_embed"][0]), "pos_embed": pack(cache["hook_pos_embed"][0]),
        "layers": layers,
        "ln_final_scale": pack(cache["ln_final.hook_scale"][0]),
        "top": [[dec(i), round(float(v), 5)] for v, i in zip(top.values, top.indices)],
        "logit_lens": lens,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    (out / "walkthrough.json").write_text(json.dumps(data))
    size = (out / "walkthrough.json").stat().st_size
    (out / "RESULTS.md").write_text(f"# Walkthrough export: {data['model']}\n\nPrompt: `{a.prompt}`, {len(strs)} tokens. "
                                    f"walkthrough.json is {size / 1e6:.1f} MB. Top prediction: {data['top'][0]}. "
                                    f"Took {time.time() - t0:.0f}s.\n")
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
