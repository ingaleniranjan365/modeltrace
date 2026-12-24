import numpy as np
from analyze import *
lg, c = run(X)
nA = (np.array(SEQS) == 0).sum(1); nB = (np.array(SEQS) == 1).sum(1)
def r2(F, y):
    F1 = np.c_[F, np.ones(len(F))]
    # 5-fold-ish holdout: fit on even rows, test on odd
    tr, te = np.arange(len(F)) % 2 == 0, np.arange(len(F)) % 2 == 1
    w, *_ = np.linalg.lstsq(F1[tr], y[tr], rcond=None)
    pred = F1[te] @ w
    return 1 - ((y[te] - pred) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
targets = {}
rowsF = {}
stages = [("embed", c["embed"])]
for l in range(L):
    stages += [(f"L{l} attn", c[("resid_mid", l)]), (f"L{l} mlp", c[("resid_mid", l)] + c[("mlp", l)])]
print("Linear probe R^2 (held-out half) at each output step's position, per stage.")
print("Quantities: nA = number of A in input; nAB = A+B in input; dA = nA - k; dAB = nAB - k (k = step).")
print("The answer is A if dA>0, else B if dAB>0, else C.\n")
for k in range(6):
    pos = 5 + k
    ys = {"nA": nA, "nAB": nA + nB, "dA": nA - k, "dAB": nA + nB - k}
    print(f"step {k}")
    for name, x in stages:
        F = x[:, pos]
        print(f"  {name:8s} " + "  ".join(f"{q}:{r2(F, y):.2f}" if y.std() > 0 else f"{q}:const" for q, y in ys.items()))
