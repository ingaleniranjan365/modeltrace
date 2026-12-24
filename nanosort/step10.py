"""Switch neuron families off, rather than resampling them: set each family's activation to its average when the
answer is B (when neither A- nor C-neurons fire). Prediction if A-neurons say 'A' and C-neurons say 'C', with B as the
default: switching off A-families turns A answers into B, and leaves B and C answers alone."""
import numpy as np, json
from analyze import X, Y, full_acc, L
from nsutil import run_h, hid0
fam = json.load(open("step9_families.json"))["family_neurons"]
offB = {l: hid0[l][:, 5:11][Y == 1].mean(0) for l in range(L)}        # per-neuron mean activation when the answer is B
def acc_by_answer(lg):
    pred = lg[:, 5:11].argmax(-1)
    return [round(float((pred[Y == c] == c).mean()), 3) for c in range(3)], pred
def off(sets):
    def hk(layer, h):
        idx = sets.get(layer)
        if not idx: return h
        h = h.copy(); h[:, :, idx] = offB[layer][idx]; return h
    lg, _, _ = run_h(X, hk); a, pred = acc_by_answer(lg); return a, full_acc(lg), pred
rows = []
tests = [(f"layer {l} {k}-family off", {l: fam[str(l)][k]}) for l in range(L) for k in "AC" if fam[str(l)][k]]
tests += [("A-families off, all layers", {l: fam[str(l)]["A"] for l in range(L)}), ("C-families off, all layers", {l: fam[str(l)]["C"] for l in range(L)}),
          ("layer 2 B-family off", {2: fam["2"]["B"]})]
print("switch families off (set to their 'answer is B' level); accuracy on answers that should be A / B / C, all-6, and what wrong answers became")
for name, sets in tests:
    a, a6, pred = off(sets)
    wa = np.bincount(pred[(Y == 0) & (pred != 0)], minlength=3).tolist(); wb = np.bincount(pred[(Y == 1) & (pred != 1)], minlength=3).tolist(); wc = np.bincount(pred[(Y == 2) & (pred != 2)], minlength=3).tolist()
    print(f"  {name:28s} A {a[0]:.2f} B {a[1]:.2f} C {a[2]:.2f}  all6 {a6:.2f}  wrong A->{wa} B->{wb} C->{wc}")
    rows.append(dict(name=name, acc_A=a[0], acc_B=a[1], acc_C=a[2], all6=round(float(a6), 3), wrong_A_became=wa, wrong_B_became=wb, wrong_C_became=wc))
json.dump(rows, open("step10_families_off.json", "w"), indent=1)
