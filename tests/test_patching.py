"""Patching and matched controls on a tiny random model: no downloads."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeltrace import core  # noqa: E402
from modeltrace.testing import tiny_lens  # noqa: E402

lens = tiny_lens()
m = lens.model
clean = torch.tensor([[1, 5, 9, 13, 5, 7]])
corrupt = torch.tensor([[1, 6, 10, 14, 11, 7]])

# patching everything at layer 0 restores the clean run exactly
pos = {f"p{i}": i for i in range(6)}
names = {"blocks.0.hook_resid_pre"}
with torch.no_grad():
    _, cache = m.run_with_cache(clean, names_filter=lambda n: n in names)
    def all_pos(x, hook):
        return cache["blocks.0.hook_resid_pre"].clone()
    ld = core.logit_diff(m.run_with_hooks(corrupt, fwd_hooks=[("blocks.0.hook_resid_pre", all_pos)]), 5, 6)
r = core.patch_residual(m, clean, corrupt, 5, 6, pos, layers=[0, 2])
assert abs(ld - r["clean"]) < 1e-4, (ld, r["clean"])
# at layer 0 the residual stream is just the token embedding: patching a position whose token is the same in both
# prompts (0 and 5) changes nothing
assert abs(r["recovery"][0]["p0"]) < 1e-5 and abs(r["recovery"][0]["p5"]) < 1e-5, r["recovery"][0]
assert any(abs(v) > 1e-3 for v in r["recovery"][2].values()), r["recovery"][2]

h = core.patch_heads(m, clean, corrupt, 5, 6)
assert h["recovery"].shape == (3, 4)
att = core.attention_to(m, clean, 1, 0, {"a": 0, "b": 4})
assert 0 <= att["a"] <= 1 and 0 <= att["b"] <= 1

t = core.trace(lens, clean, top_k=4)
top = t.top(4)
res = core.prove(lens, clean, top, controls=6, control="matched")
assert res["control"] == "matched" and res["controls"] == 6 and 0 < res["p_value"] <= 1, res
print("ALL OK (patching, matched controls)")
