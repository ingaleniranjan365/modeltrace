"""One real training-style backward pass through GPT-2 small, for the training blog's cover.

Text: the IOI sentence from the forward-pass cover, ending with its answer. Loss = average next-token cross-entropy over
every position (teacher forcing, as in training). Saves, per layer: each head's weight-slope size (W_Q, W_K, W_V and
W_O for that head), the MLP's per-neuron slope size (its W_in column), and the size of the slope passed back to each
token's residual-stream vector. Writes backward-ioi.json and RESULTS.md to --out.
"""
import argparse
import json
import time
from pathlib import Path

import torch

PROMPT = "When Mary and John went to the store, John gave a drink to Mary"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.tiny:
        from modeltrace.testing import tiny_lens
        model = tiny_lens().model
    else:
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
    toks = model.to_tokens(PROMPT); strs = model.to_str_tokens(PROMPT); cfg = model.cfg
    resid = {}

    def keep(key):
        def f(g, hook):
            resid[key] = g[0].detach().norm(dim=-1).tolist()
        return f

    model.reset_hooks()
    for L in range(cfg.n_layers):
        model.add_hook(f"blocks.{L}.hook_resid_pre", keep(f"pre{L}"), dir="bwd")
    model.add_hook(f"blocks.{cfg.n_layers - 1}.hook_resid_post", keep("post"), dir="bwd")
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(toks)
        logp = torch.log_softmax(logits[0, :-1].float(), -1)
        tgt = toks[0, 1:]
        per_pos = -logp.gather(1, tgt[:, None])[:, 0]
        loss = per_pos.mean()
        loss.backward()
    model.reset_hooks()
    layers = []
    for L in range(cfg.n_layers):
        at, m = model.blocks[L].attn, model.blocks[L].mlp
        head = (at.W_Q.grad.pow(2).sum((1, 2)) + at.W_K.grad.pow(2).sum((1, 2)) + at.W_V.grad.pow(2).sum((1, 2))
                + at.W_O.grad.pow(2).sum((1, 2))).sqrt()
        neuron = m.W_in.grad.pow(2).sum(0).sqrt()
        layers.append({"head": head.tolist(), "neuron": neuron.tolist(), "resid": resid[f"pre{L}"],
                       "attn_total": float(head.pow(2).sum().sqrt()), "mlp_total": float(neuron.pow(2).sum().sqrt())})
    res = {"prompt": PROMPT, "tokens": strs, "loss": float(loss), "per_pos_loss": per_pos.tolist(),
           "targets": [model.to_string(t) if not a.tiny else str(int(t)) for t in tgt],
           "p_target": per_pos.neg().exp().tolist(), "resid_final": resid["post"],
           "embed_grad": float(model.embed.W_E.grad.norm()), "layers": layers, "seconds": round(time.time() - t0, 1)}
    (out / "backward-ioi.json").write_text(json.dumps(res))
    rows = ["| Layer | Attention slopes (size) | MLP slopes (size) |", "|---|---|---|"]
    rows += [f"| {L + 1} | {d['attn_total']:.3f} | {d['mlp_total']:.3f} |" for L, d in enumerate(layers)]
    (out / "RESULTS.md").write_text("\n".join([
        "# One backward pass through GPT-2 small", "", f"Text: `{PROMPT}`", "",
        f"Average next-token loss over {len(per_pos)} positions: **{res['loss']:.3f}**. Last token `Mary`: "
        f"{res['p_target'][-1] * 100:.0f}% given.", "", "Size of each layer's weight slopes (the gradient's length):", "",
        *rows, "", "Data for the blog cover: backward-ioi.json.", ""]))
    print(f"loss {res['loss']:.3f}, wrote {out}/backward-ioi.json ({res['seconds']} s)")


if __name__ == "__main__":
    main()
