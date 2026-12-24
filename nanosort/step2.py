import numpy as np
from analyze import *
base, c0 = run(X)
def ablate(kind, l, hh, mode):
    def hook(name, layer, val):
        if name != kind or layer != l: return None
        v = val.copy()
        if kind == "heads":
            v[:, hh] = 0 if mode == "zero" else val[:, hh].mean(0, keepdims=True)
        else:
            v = v * 0 if mode == "zero" else np.broadcast_to(val.mean(0, keepdims=True), val.shape).copy()
        return v
    return hook
print("teacher-forced accuracy per output step (6 steps) and all-6-correct, after ablating one part")
for mode in ["zero", "mean"]:
    print(f"\n== {mode} ablation ==")
    for l in range(L):
        for hh in range(H):
            lg, _ = run(X, ablate("heads", l, hh, mode))
            print(f"L{l}H{hh}  ", acc_by_pos(lg).round(2), f"all6 {full_acc(lg):.2f}")
        lg, _ = run(X, ablate("mlp", l, None, mode))
        print(f"L{l}MLP ", acc_by_pos(lg).round(2), f"all6 {full_acc(lg):.2f}")
# pairs (mean ablation), report worst
res = []
parts = [("heads", l, h) for l in range(L) for h in range(H)] + [("mlp", l, None) for l in range(L)]
for i in range(len(parts)):
    for j in range(i+1, len(parts)):
        a, b = parts[i], parts[j]
        ha, hb = ablate(*a, "mean"), ablate(*b, "mean")
        def hook(n, l, v, ha=ha, hb=hb):
            r = ha(n, l, v); v2 = r if r is not None else v
            r2 = hb(n, l, v2); return r2 if r2 is not None else (r if r is not None else None)
        lg, _ = run(X, hook)
        res.append((full_acc(lg), a, b))
res.sort(key=lambda r: r[0])
print("\nworst pairs under mean ablation (all-6 correct):")
for r in res[:10]: print(f"  {r[0]:.2f}", r[1], r[2])
