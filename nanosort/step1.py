import numpy as np
from analyze import *
lg, c = run(X)
print("teacher-forced acc per output step:", acc_by_pos(lg).round(3), "all-6:", full_acc(lg))
print("\nlogit lens: accuracy per output step if we read the residual stream after each stage")
stages = [("embed", c["embed"])]
for l in range(L):
    stages += [(f"L{l} after attn", c[("resid_mid", l)]), (f"L{l} after mlp", c[("resid_mid", l)] + c[("mlp", l)])]
for name, x in stages:
    print(f"{name:18s}", acc_by_pos(lens(x)).round(2))
