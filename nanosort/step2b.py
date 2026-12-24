"""Resample ablation: replace a part's output with the same part's output on a different random input
(same positions). Averaged over 5 random pairings. Fairer than zero or mean for a nonlinear model."""
import numpy as np
from analyze import *
rng = np.random.default_rng(0)
perms = [rng.permutation(len(X)) for _ in range(5)]
_, c0 = run(X)
def resample(kind, l, hh, perm):
    def hook(name, layer, val):
        if name != kind or layer != l: return None
        v = val.copy(); src = c0[(kind, l)][perm]
        if kind == "heads": v[:, hh] = src[:, hh]
        else: v = src.copy()
        return v
    return hook
print("resample ablation: per-step accuracy, all-6 correct (mean of 5 pairings)")
for l in range(L):
    for kind, hh in [("heads", 0), ("heads", 1), ("heads", 2), ("mlp", None)]:
        accs, alls = [], []
        for p in perms:
            lg, _ = run(X, resample(kind, l, hh, p)); accs.append(acc_by_pos(lg)); alls.append(full_acc(lg))
        nm = f"L{l}H{hh}" if kind == "heads" else f"L{l}MLP"
        print(f"{nm:6s}", np.mean(accs, 0).round(2), f"all6 {np.mean(alls):.2f}")
