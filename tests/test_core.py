"""The trace and the proof on a tiny random model and random SAEs: no downloads, so it runs anywhere."""
import json
import sys
from pathlib import Path

import torch
from sae_lens import SAE, SAEConfig
from transformer_lens import HookedTransformer, HookedTransformerConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeltrace import core, export  # noqa: E402

torch.manual_seed(0)
cfg = HookedTransformerConfig(n_layers=3, d_model=32, d_head=8, n_heads=4, d_mlp=64, n_ctx=16, d_vocab=60,
                              act_fn="gelu", normalization_type="LN")
model = HookedTransformer(cfg)
saes = {}
for L in range(3):
    sae = SAE(SAEConfig(architecture="standard", d_in=32, d_sae=128, activation_fn_str="relu", apply_b_dec_to_input=True,
                        finetuning_scaling_factor=False, context_size=16, model_name="tiny", hook_name=f"blocks.{L}.hook_resid_pre",
                        hook_layer=L, hook_head_index=None, prepend_bos=False, dataset_path="", dataset_trust_remote_code=False,
                        normalize_activations="none", dtype="float32", device="cpu", sae_lens_training_version=None))
    with torch.no_grad():
        sae.W_enc.normal_(0, 0.3)
        sae.W_dec.copy_(sae.W_enc.T / sae.W_enc.T.norm(dim=1, keepdim=True))
        sae.b_enc.fill_(0.05)
    saes[L] = sae
lens = core.Lens(model, saes)
toks = torch.tensor([[1, 5, 9, 13, 2, 7]])

t = core.trace(lens, toks, top_k=4)
assert len(t.layers) == 3 and all(L["active"] > 0 for L in t.layers), t.layers
assert t.prediction and abs(sum(p for _, p in t.prediction)) <= 1.0
top = t.top(4)
assert top and all(f.activation > 0 for f in top)
# attribution is activation x (decoder direction . gradient): check one by hand
f = top[0]
kept = {}
def keep(x, hook):
    x.retain_grad(); kept["x"] = x; return x
with torch.enable_grad():
    logits = model.run_with_hooks(toks, fwd_hooks=[(f"blocks.{f.layer}.hook_resid_pre", keep)])
    logits[0, -1, int(logits[0, -1].argmax())].backward()
g = kept["x"].grad[0, -1]
acts = saes[f.layer].encode(kept["x"][0, -1].detach().unsqueeze(0))[0]
assert abs(float(acts[f.id] * (saes[f.layer].W_dec[f.id] @ g)) - f.attribution) < 1e-3

# proof: switching nothing off changes nothing; switching features off changes the probability
none = core.prove(lens, toks, [], controls=0)
assert none["probability_before"] == none["probability_after"], none
res = core.prove(lens, toks, top, controls=3)
assert res["probability_before"] != res["probability_after"] and res["controls"] == 3, res
assert res["verdict"].startswith(("causal", "not shown")), res

d = export.to_dict(t)
json.dumps(d, default=str)
assert d["note"].startswith("feature labels")

# OpenTelemetry: spans go to a local OTLP receiver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
got = []
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        got.append(self.rfile.read(int(self.headers["content-length"])))
        self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
tid = export.to_otel(t, f"http://127.0.0.1:{srv.server_port}", model="tiny")
srv.shutdown()
assert len(tid) == 32 and len(got) == 4 and b"layer 1" in b"".join(got), (tid, len(got))
print("ALL OK (modeltrace core)")
