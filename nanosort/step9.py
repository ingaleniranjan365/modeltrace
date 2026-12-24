"""Neuron families. At the answer positions, classify each MLP neuron by how well its activation tracks
'answer is A' or 'answer is C' (point-biserial r over all 729 x 6 answer positions). Then resample whole families."""
import numpy as np, json
from analyze import X, Y, full_acc, L
from nsutil import run_h, hid0, perms
ans = {c: (Y == c) for c in range(3)}
fam = {}
print("family sizes per layer (|r| > 0.8 with the answer letter; 'A' = fires when the answer is A, 'C' = when it is C)")
for l in range(L):
    act = hid0[l][:, 5:11]                       # 729 x 6 x 192
    a = act.reshape(-1, act.shape[-1])
    r = {c: np.array([np.corrcoef(a[:, n], ans[c].ravel().astype(float))[0, 1] if a[:, n].std() > 1e-6 else 0 for n in range(a.shape[1])]) for c in range(3)}
    fam[l] = {"A": np.where(r[0] > 0.8)[0], "C": np.where(r[2] > 0.8)[0], "B": np.where(r[1] > 0.8)[0],
              "notA": np.where(r[0] < -0.8)[0], "notC": np.where(r[2] < -0.8)[0]}
    print(f"  layer {l}: A {len(fam[l]['A'])}, C {len(fam[l]['C'])}, B {len(fam[l]['B'])}, "
          f"anti-A {len(fam[l]['notA'])}, anti-C {len(fam[l]['notC'])};  best r with B: {np.nanmax(r[1]):.2f}")

def acc_by_answer(lg):
    pred = lg[:, 5:11].argmax(-1)
    return [round(float((pred[Y == c] == c).mean()), 3) for c in range(3)]

def resample(sets):
    res = []
    for pm in perms:
        def hk(layer, h):
            idx = sets.get(layer)
            if idx is None or len(idx) == 0: return h
            h = h.copy(); h[:, :, idx] = hid0[layer][pm][:, :, idx]; return h
        lg, _, _ = run_h(X, hk); res.append((full_acc(lg), acc_by_answer(lg), lg[:, 5:11].argmax(-1)))
    return res

out = {"family_sizes": {l: {k: len(v) for k, v in fam[l].items()} for l in range(L)}, "family_neurons": {l: {k: v.tolist() for k, v in fam[l].items()} for l in range(L)}, "ablations": []}
print("\nresample whole families (from other inputs); accuracy on answers that should be A / B / C, and all-6 correct")
tests = [(f"layer {l} A-family", {l: fam[l]["A"]}) for l in range(L)] + [(f"layer {l} C-family", {l: fam[l]["C"]}) for l in range(L)]
tests += [("A-families, all layers", {l: fam[l]["A"] for l in range(L)}), ("C-families, all layers", {l: fam[l]["C"] for l in range(L)}),
          ("A and C families, all layers", {l: np.concatenate([fam[l]["A"], fam[l]["C"]]) for l in range(L)})]
for name, sets in tests:
    res = resample(sets)
    a6 = np.mean([r[0] for r in res]); ab = np.mean([r[1] for r in res], 0)
    # what do the broken A answers turn into?
    pred = res[0][2]; wrongA = pred[(Y == 0) & (pred != 0)]; wrongC = pred[(Y == 2) & (pred != 2)]
    into = {"A->": np.bincount(wrongA, minlength=3).tolist(), "C->": np.bincount(wrongC, minlength=3).tolist()}
    print(f"  {name:30s} A {ab[0]:.2f}  B {ab[1]:.2f}  C {ab[2]:.2f}   all6 {a6:.2f}   wrong A answers became [A,B,C] {into['A->']}, wrong C became {into['C->']}")
    out["ablations"].append(dict(name=name, acc_answer_A=round(float(ab[0]), 3), acc_answer_B=round(float(ab[1]), 3), acc_answer_C=round(float(ab[2]), 3), all6=round(float(a6), 3), wrong_A_became_ABC=into["A->"], wrong_C_became_ABC=into["C->"]))
json.dump(out, open("step9_families.json", "w"), indent=1, default=int)
