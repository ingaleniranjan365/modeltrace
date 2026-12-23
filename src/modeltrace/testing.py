"""A tiny random model and random SAEs with a word-level stand-in tokenizer: no downloads, so code that uses a real
preset can be checked anywhere. Results from it mean nothing."""
from __future__ import annotations

import re

import torch

from .core import Lens


class _Tok:
    padding_side = "right"

    def __init__(self, size: int):
        self.size, self.ids, self.words = size, {}, {}

    def id(self, w: str) -> int:
        if w not in self.ids:
            i = 1 + len(self.ids) % (self.size - 1)
            self.ids[w] = i
            self.words.setdefault(i, w)
        return self.ids[w]

    def decode(self, ids) -> str:
        return "".join(self.words.get(int(i), "?") for i in ids)


def tiny_lens(layers: int = 3, d_model: int = 32, vocab: int = 500, seed: int = 0) -> Lens:
    from sae_lens import SAE, SAEConfig
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    torch.manual_seed(seed)
    cfg = HookedTransformerConfig(n_layers=layers, d_model=d_model, d_head=8, n_heads=4, d_mlp=2 * d_model, n_ctx=64,
                                  d_vocab=vocab, act_fn="gelu", normalization_type="LN")
    model = HookedTransformer(cfg)
    tok = _Tok(vocab)

    def words(s: str) -> list[str]:
        return ["<bos>"] + re.findall(r" ?[^\s]+", s)

    model.tokenizer = tok
    model.to_str_tokens = lambda s, **k: words(s)
    model.to_tokens = lambda s, **k: torch.tensor([[tok.id(w) for w in words(s)]])
    model.to_single_token = lambda s: tok.id(s)
    saes = {}
    for L in range(layers):
        sae = SAE(SAEConfig(architecture="standard", d_in=d_model, d_sae=4 * d_model, activation_fn_str="relu",
                            apply_b_dec_to_input=True, finetuning_scaling_factor=False, context_size=64, model_name="tiny",
                            hook_name=f"blocks.{L}.hook_resid_pre", hook_layer=L, hook_head_index=None,
                            prepend_bos=False, dataset_path="", dataset_trust_remote_code=False,
                            normalize_activations="none", dtype="float32", device="cpu", sae_lens_training_version=None))
        with torch.no_grad():
            sae.W_enc.normal_(0, 0.3)
            sae.W_dec.copy_(sae.W_enc.T / sae.W_enc.T.norm(dim=1, keepdim=True))
            sae.b_enc.fill_(0.05)
        saes[L] = sae
    return Lens(model, saes, "tiny")


def free_gb(path: str = ".") -> float:
    import shutil
    return shutil.disk_usage(path).free / 1e9
