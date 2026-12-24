import numpy as np
from analyze import *
lg, c = run(X)
B = len(X)
# attention by letter, from each output-prediction position (5..10), to input slots (0..5) and to output slots (6..)
print("Layer-0/1 heads: average attention weight per key token, split by the key's letter and whether it is an input or an already-output slot")
for l in range(2):
    pat = c[("pattern", l)]  # B H T T
    for hh in range(H):
        rows = []
        for k in range(6):
            q = 5 + k
            w = pat[:, hh, q, :q+1]
            toks = X[:, :q+1]
            isin = np.arange(q+1) < 6
            d = {}
            for let in range(3):
                m_in = (toks == let) & isin; m_out = (toks == let) & ~isin
                # mean weight per key of that type (among inputs where such keys exist)
                win = (w * m_in).sum(1) / np.maximum(m_in.sum(1), 1)
                wout = (w * m_out).sum(1) / np.maximum(m_out.sum(1), 1)
                d[let] = (win[m_in.sum(1) > 0].mean(), wout[m_out.sum(1) > 0].mean() if (m_out.sum(1) > 0).any() else np.nan)
            rows.append(" ".join(f"{'ABC'[x]}:in{d[x][0]:.2f}/out{d[x][1]:.2f}" for x in range(3)))
        print(f" L{l}H{hh}")
        for k, r in enumerate(rows): print(f"   step {k}: {r}")
