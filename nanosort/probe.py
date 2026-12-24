import itertools, numpy as np
from nano import forward, sort_with, L, H
allseq = list(itertools.product(range(3), repeat=6))
def acc(**kw): return sum(sort_with(s, **kw) == sorted(s) for s in allseq) / len(allseq)
print("ablate one part -> fraction of the 729 inputs still sorted")
for l in range(L):
    print(f" layer {l}: " + "  ".join(f"head {h}: {acc(ablate={(l,h)}):.2f}" for h in range(H)) + f"  mlp: {acc(ablate={('mlp',l)}):.2f}")
# what does each head look at, at output steps? average attention by source type
seq = (2,1,0,1,1,2); toks = list(seq) + sorted(seq)
_, st = forward(toks[:-1], keep=True)
np.set_printoptions(precision=2, suppress=True)
for l in range(L):
    for h in range(H):
        a = st[l]["pattern"][h]
        print(f"L{l}H{h} rows 5..10 (predicting outputs), attention over 11 slots:"); print(a[5:, :])
