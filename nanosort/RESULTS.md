# How nano-gpt sorts: findings so far

The model is the 3-layer nano GPT that sorts six letters, with the minGPT demo weights shipped in Brendan Bycroft's llm-viz.
- Size: 3 layers, 3 heads per layer, 48 dimensions.
- Task: it reads six letters, each A, B or C, then writes them back sorted, one at a time.

Every number here is measured over all 729 possible inputs.
- **Teacher-forced:** the correct earlier outputs are fed in, and accuracy is checked at each of the six output steps (step 0 is the first letter written).
- **Code:** `analyze.py` is the batched harness. `step1.py` to `step7.py` are the experiments, and each section below names its script.

## The short answer

**The rule it follows.** The letter it writes at step k is:
- A if k is less than the number of A's in the input;
- otherwise B if k is less than the number of A's plus B's;
- otherwise C.

It reads two counts from the input, nA and nA+nB, and compares them with its own position. It does not track what it has already written.

**Who does what:**
- **Layer-0 attention** does the counting.
- **Layer-1 attention** carries more of the count to where the answer is written.
- **The MLPs** turn "count against position" into a letter:
  - MLP0 settles the first two steps;
  - MLP1 settles the middle steps;
  - MLP2 writes the final answer strongly, though by then it is mostly already decided.

## 1. When does the right letter appear? (logit lens, `step1.py`)

Method: read the residual stream after each stage with the model's own final layer norm and output matrix, and check how often the top letter is right at each output step.

| Read after | step 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| embeddings only | 0.67 | 0.73 | 0.58 | 0.68 | 0.65 | 0.91 |
| layer 0 attention | 0.90 | 0.84 | 0.64 | 0.74 | 0.84 | 1.00 |
| layer 0 MLP | **1.00** | **0.98** | 0.70 | 0.72 | 0.73 | 0.91 |
| layer 1 attention | 1.00 | 0.98 | 0.86 | 0.85 | 0.91 | 0.98 |
| layer 1 MLP | 1.00 | 1.00 | **1.00** | **0.97** | **0.99** | 1.00 |
| layer 2 (end) | 1 | 1 | 1 | 1 | 1 | 1 |

Baselines for comparison (`baselines.py`):
- Always guessing the most common letter scores 0.91, 0.65, 0.58, 0.58, 0.65 and 0.91 across the steps.
- Step 0 is easy because almost every input has an A.

What it shows:
- The easy steps at either end are settled by the end of layer 0.
- The hard middle steps (2 to 4) are settled by the end of layer 1.

## 2. Which parts matter? (ablation, `step2.py`, `step2b.py`)

**Method: resample ablation.** Replace one part's output with the same part's output on a different random input, then check whether all six letters are still right. I averaged this over 5 random pairings. It's the fairest test here: zeroing or using the mean can mislead in a network like this (see the caveat below).

| Part | All six letters still right |
|---|---|
| layer 0 heads 0, 1, 2 | 0.69, 0.61, 0.80 |
| layer 0 MLP | **0.09** |
| layer 1 heads 0, 1, 2 | 0.88, 0.85, 0.91 |
| layer 1 MLP | **0.31** |
| layer 2 heads 0, 1, 2 | 0.99, 0.98, 0.98 |
| layer 2 MLP | **0.10** |
| all 3 heads of layer 0 together | **0.10** |
| all 3 heads of layer 1 together | **0.22** |
| all 3 heads of layer 2 together | 0.60 |

What it shows:
- The three layer-0 heads back each other up. Lose one and it still mostly works; lose all three and it collapses.
- The same holds, more weakly, for layer 1.
- The MLPs are essential.

**Caveat on MLP2.** Zeroing MLP2 leaves 98% of inputs fully sorted, but giving it another input's output drops that to 10%. So what MLP2 writes is redundant with what is already in the stream, but it's strong enough to override that stream when it's wrong. It amplifies a decision that has mostly been made.

## 3. Layer-0 heads count letters (`step3.py`, `step4.py`, `step5.py`)

**Where they look.** Each layer-0 head's attention depends on the output step. At step 0 they look at the input's A's, in the middle at the B's, and near the end at the C's. Head 2 is the sharpest.

| Step | Weight on each input A | each B | each C |
|---|---|---|---|
| 0 | 0.48 | 0.08 | 0.01 |
| 3 | 0.06 | 0.14 | 0.24 |
| 5 | 0.00 | 0.04 | 0.54 |

**What they write.** With six inputs and a letter preference, the softmax mix of the head's values depends smoothly on how many of each letter there are. A linear probe on any single layer-0 head's output recovers nA and nA+nB:
- held-out R² of 0.97 to 1.00 for steps 1 to 4;
- about 0.85 to 0.98 for heads 0 and 1 at step 5, and weaker for head 2 there.

From the embeddings alone, the same probes reach only 0.07 to 0.69.

**After the whole of layer 0's attention**, both counts are readable at the position where the answer is written: R² of about 0.99 at every step, except nA at step 5, where the probe overfits.

## 4. Where does the count travel? (activation patching, `step6.py`)

**Method.** Take 1,458 pairs of inputs that differ in one slot: an A in the clean input is a B in the corrupt one.
- At step k = nA(clean) − 1, the clean answer is A and the corrupt answer is B.
- The earlier outputs fed in are identical in both.

Copy one piece of the clean run into the corrupt run and measure how much of the A-minus-B logit gap comes back. The clean gap is +10.8 and the corrupt gap is −9.8.

**Residual stream:**

| Patched | the changed input slot | the slot writing the answer | everything else |
|---|---|---|---|
| before layer 0 | 1.00 | 0.02 | 0.00 |
| before layer 1 | 0.49 | 0.29 | 0.08 |
| before layer 2 | 0.11 | 0.88 | 0.05 |
| after layer 2 | 0.02 | 1.00 | 0.00 |

The information starts at the changed input slot. Layer-0 attention moves part of it (0.29) to the answer slot, and layer-1 attention moves most of the rest (0.88).

**Single parts, at the answer slot only:**
- any one head: 0.03 to 0.06;
- all three layer-0 heads together: 0.29;
- MLP0: 0.11;
- MLP1: 0.46;
- MLP2: 0.91.

**Edge case:** when k = 0 and the changed slot is slot 5, the answer slot and the changed slot are the same. That's a small share of the pairs.

## 5. Position, not "letters still owed" (`step7.py`)

**Test 1.** Take inputs with one A, and force the first output to B, which is wrong. The model then writes B in all 186 cases. It never goes back for the A it skipped.

**Test 2.** Take inputs with two A's and feed in A then B. It writes B in 225 cases and C in 15. That matches the step-number rule exactly (100%): the 15 C's are the inputs with no B. It never writes the owed A.

**Test 3.** Feed in random earlier outputs, most of them wrong, across 3,645 cases.
- The step-number rule predicts what it writes 94% of the time.
- A rule that tracks which letters are still owed predicts only 42%.

So the model works out "which letter belongs at position k" from the input counts and its position. It does not keep a running tally of what it has written. That works because during normal sorting its own earlier outputs are always right.

## Still unknown

- **How the MLPs compare a count with the step.** Which neurons fire, and whether it is a threshold per (count, step) pair.
- **What the layer-1 heads add.** Their attention is close to uniform, yet they carry most of the count to the answer slot. Perhaps they re-read the counts that layer 0 wrote at other positions.
- **Why MLP2 is so strong** when the answer is mostly settled before it.
- **The exact form of the count.** The head outputs aren't one clean number: the first principal component explains only 51–72% of the variance, and it lines up with nA+nB or nC rather than nA.
