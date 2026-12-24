"""Write data.json for the nanosort walkthrough page: the model's weights (float32, base64), the neuron families,
and the two count-probe directions (after layer 1 attention, at the answer positions, teacher-forced)."""
import base64, json, sys
import numpy as np
from analyze import X, run, C
from nano import P
lg, cc = run(X)
nA = (X[:, :6] == 0).sum(1); nAB = nA + (X[:, :6] == 1).sum(1)
x = cc[("resid_mid", 1)][:, 5:11].reshape(-1, C)
A1 = np.c_[x, np.ones(len(x))]
wA, *_ = np.linalg.lstsq(A1, np.repeat(nA, 6).astype(float), rcond=None)
wAB, *_ = np.linalg.lstsq(A1, np.repeat(nAB, 6).astype(float), rcond=None)
fam = json.load(open("step9_families.json"))["family_neurons"]
enc = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()
W = {k: {"shape": list(v.shape), "f32": enc(v)} for k, v in P.items() if not k.endswith("attn.bias")}
out = {"weights": W,
       "families": {l: {"A": fam[l]["A"], "C": fam[l]["C"]} for l in ("0", "1", "2")},
       "probe": {"nA": [round(float(t), 6) for t in wA], "nAB": [round(float(t), 6) for t in wAB]}}
json.dump(out, open(sys.argv[1], "w"))
print("ok", sum(v.size for k, v in P.items() if not k.endswith("attn.bias")), "params")
