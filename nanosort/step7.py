"""Does the model track position (step k) or what it has already written? Feed it a wrong earlier output and see.
Inputs with exactly one A and at least one B. Force the first output to B (wrong: it should be A).
- If the model counts 'A still owed' (A in input minus A already written), step 1 should be A.
- If it only compares step number with the A count (k=1 >= nA=1), step 1 should be B."""
import numpy as np
from analyze import *
rows = [s for s in SEQS if s.count(0) == 1 and s.count(1) >= 1]
X1 = np.array([list(s) + [1] + [0]*4 for s in rows])   # only position 6 matters for the prediction at pos 6
lg, _ = run(X1)
pred = lg[:, 6].argmax(-1)
print(len(rows), "inputs; step-1 prediction after a forced wrong 'B':", {"ABC"[v]: int((pred == v).sum()) for v in range(3)})
rows2 = [s for s in SEQS if s.count(0) == 2]
X2 = np.array([list(s) + [0, 1] + [0]*3 for s in rows2])   # outputs so far: A then wrongly B; owed A = 1
lg2, _ = run(X2); p2 = lg2[:, 7].argmax(-1)
print(len(rows2), "inputs with two A's, forced 'A','B'; step-2 prediction:", {"ABC"[v]: int((p2 == v).sum()) for v in range(3)},
      "(owed-count logic says A; step-number logic says B or C)")
