import numpy as np
from analyze import *
for k in range(6):
    vals, cnt = np.unique(Y[:, k], return_counts=True)
    best = cnt.max() / len(Y)
    rep = (Y[:, k] == Y[:, k-1]).mean() if k else float("nan")
    print(f"step {k}: best constant guess {best:.2f} ({'ABC'[vals[cnt.argmax()]]}), 'same as previous output' {rep:.2f}")
