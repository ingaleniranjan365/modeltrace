import numpy as np
from analyze import *
from step4 import r2, nA, nB
lg, c = run(X)
print("R^2 of nA and nAB from ONE layer-0 head's output (48-d), per step; and from the token+position embedding alone")
for k in range(6):
    pos = 5 + k
    line = f"step {k}: embed nA {r2(c['embed'][:, pos], nA):.2f} nAB {r2(c['embed'][:, pos], nA+nB):.2f} | "
    for hh in range(H):
        F = c[("heads", 0)][:, hh, pos]
        line += f"H{hh} nA {r2(F, nA):.2f} nAB {r2(F, nA+nB):.2f} | "
    print(line)
# also: a single direction? Fit 1-D: project head output on best direction and check monotone in count
print("\nIs it one number? Top principal component of each L0 head's output at step 2, correlation with nA and nAB:")
for hh in range(H):
    F = c[("heads", 0)][:, hh, 7]; F = F - F.mean(0)
    u, s, vt = np.linalg.svd(F, full_matrices=False)
    pc = F @ vt[0]
    print(f"  H{hh}: var explained by PC1 {s[0]**2/(s**2).sum():.2f}, corr(PC1,nA) {np.corrcoef(pc,nA)[0,1]:+.2f}, corr(PC1,nAB) {np.corrcoef(pc,nA+nB)[0,1]:+.2f}, corr(PC1,nC) {np.corrcoef(pc,6-nA-nB)[0,1]:+.2f}")
