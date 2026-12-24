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
- **The MLPs** turn "count against position" into a letter, with two families of threshold neurons (section 6):
  - "A-neurons" fire when the step is below nA, and push A;
  - "C-neurons" fire when the step has reached nA+nB, and push C;
  - B is the default: when neither family fires, the answer is B.

  MLP0 settles the first two steps, MLP1 the middle steps. MLP2 repeats the decision as a second, equally large vote
  (section 9).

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

## 6. How the MLPs turn counts into a letter (`step8.py`, `step9.py`, `step10.py`)

Write the decision as two margins at output step k:
- dA = nA − k (the answer is A while dA > 0);
- dB = nA + nB − k (the answer is C once dB ≤ 0; B in between).

**The key neurons each threshold one margin** (`step8.py`). I resampled each neuron of each MLP alone and ranked them
by how much the correct letter's lead shrank. For the top 12 per layer, I tabulated the activation (at the answer
positions, all 729 × 6 cases) against dA and dB:

| Neuron | Mean activation for dA = −3 … 3 | for dB = −3 … 3 | Pushes logits A / B / C |
|---|---|---|---|
| L2 n175 | −0.14 −0.11 −0.11 −0.15 **1.01 1.97 2.19** | −0.17 … −0.01 0.36 1.28 | +0.43 / −0.15 / −0.22 |
| L2 n177 | **1.23 0.78 0.32** −0.02 −0.10 −0.13 −0.15 | **1.59 1.48 1.26 1.26** −0.12 −0.14 −0.12 | −0.04 / −0.15 / +0.25 |
| L1 n162 | −0.12 −0.14 −0.12 0.03 **0.68 1.14 1.26** | … 0.22 0.85 | +0.15 / −0.18 / +0.11 |
| L1 n101 | **1.25 0.73 0.30** −0.02 −0.07 −0.09 −0.12 | **1.81 1.63 1.32 0.99** −0.06 −0.11 −0.08 | +0.03 / −0.18 / +0.22 |

- n175 is off until dA reaches 1, then rises with dA: an "answer is A" detector that writes A. Its activation
  correlates r = 0.91 with dA > 0.
- n177 is on exactly when dB ≤ 0: an "answer is C" detector that writes C (r = 0.99 with "answer is C").
- Layer-0 neurons do the same thing more softly (r ≈ 0.6). This matches the logit lens: layer 0 settles only the easy
  steps.
- No single neuron matters on its own (resampling any one keeps accuracy at 0.99 or above), because many neurons share
  each role.

**The neurons come in families** (`step9.py`). Counting neurons whose activation correlates above 0.8 with the
answer letter:

| | A-neurons | C-neurons | B-neurons |
|---|---|---|---|
| layer 0 | 0 | 8 | 0 |
| layer 1 | 27 | 24 | 0 |
| layer 2 | 36 | 33 | 23 |

**Switching the families off shows B is the default** (`step10.py`). Each family's activation is set to its average
when the answer is B, at every position:

| Switched off | Right on A answers | B answers | C answers | What the wrong answers became |
|---|---|---|---|---|
| A-families, all layers | 0.22 | 1.00 | 1.00 | 1,135 A → B, 5 A → C |
| C-families, all layers | 1.00 | 1.00 | 0.04 | 1,394 C → B |
| layer 2 A-family only | 0.65 | 1.00 | 1.00 | 509 A → B |
| layer 2 B-family only | 1.00 | 1.00 | 1.00 | none |

- Without the A-neurons, A answers turn into B; without the C-neurons, C answers turn into B.
- The other letters are untouched in both cases.
- The layer-2 "B-neurons" can be switched off with no effect. They track B but don't decide it.
- So the MLPs implement exactly the rule: "is the step below nA? then A. Has it reached nA+nB? then C. Otherwise B."
- The 22% of A answers that survive come mostly from step 0. There, the attention and embedding paths already favour
  A (the logit lens reads step 0 right at 0.90 before any MLP).

## 7. The form of the count (`step11.py`, part a)

**Linear probes at the answer positions** (all six steps pooled, fitted on half the inputs, scored on the other half):

| Read after | nA | nA+nB | step | dA | dB | "answer is A" | "answer is C" |
|---|---|---|---|---|---|---|---|
| embeddings | 0.42 | 0.37 | 1.00 | 0.81 | 0.80 | 0.61 | 0.64 |
| layer 0 attention | 0.94 | 0.95 | 1.00 | 0.98 | 0.98 | 0.84 | 0.82 |
| layer 1 attention | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 0.92 | 0.91 |
| layer 2 (end) | 0.99 | 0.99 | 1.00 | 0.98 | 0.99 | 0.98 | 0.99 |

- **The counts are plain numbers along directions.** After layer 1's attention, projecting onto the two fitted
  directions puts each input at its (nA, nA+nB) grid point almost exactly: (2, 4) lands at (2.01, 4.02), (3, 6) at
  (2.96, 6.00), (0, 3) at (−0.02, 3.02). The two directions are not orthogonal (cosine 0.77), so a single principal
  component mixes them. That's why the head outputs earlier looked like "no clean number".
- **The step is perfectly readable from the start** (position embeddings). So dA = nA − k and dB = nA + nB − k are
  linear combinations, readable at 0.98 after layer 0's attention.
- **What the layers add is the threshold.** "Answer is A/C" climbs from about 0.83 to 0.98 through the MLPs, which is
  section 6's neurons at work.

## 8. What the layer-1 heads read (`step11.py` part b, `step12.py`)

**Attention.** All three layer-1 heads spread their attention almost evenly over the earlier slots. Across steps 0
to 5, the share on input slots 0–4 falls from 0.85 to 0.43, slot 5 gets about 0.1, and the output slots take the
rest.

**Causal test** (`step12.py`). Resample, from another input, the values these heads read at one group of slots:

| Values resampled at | All six right | Step 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| input slots 0–4 | **0.46** | 0.97 | 0.87 | 0.83 | 0.81 | 0.88 | 0.98 |
| slot 5 and output slots 6–10 | 0.74 | 1.00 | 0.99 | 0.96 | 0.90 | 0.90 | 0.97 |
| all slots | 0.26 | 0.95 | 0.82 | 0.72 | 0.68 | 0.77 | 0.94 |

- **They depend most on the input slots.** Before layer 1, input slot j only knows a partial count, because the causal
  mask lets it see slots 0..j: nA is readable at R² 0.12 at slot 0, rising to 0.79 at slot 4. What it does know is its
  own letter.
- **A near-uniform average over the input slots is, in effect, the letter frequencies.** So layer 1 makes a second,
  even-weighted count of the input. That reads differently from layer 0's position-dependent attention, and it sharpens
  the margins (the probes rise from 0.94–0.98 to 0.99–1.00 here).
- **The later slots help too** (0.74 when resampled). After layer 0 they already hold the full counts (R² 0.96–1.00),
  so averaging over them reinforces the same numbers.

## 9. Why MLP2 is strong but redundant (`step11.py`, part c)

- **The decision is made before MLP2.** Before MLP2, the stream already picks the right letter at 99.7% of the 729 × 6
  answer positions.
- **MLP2's vote is always right, and as large as the stream's lead.** Read directly through the output layer, it picks
  the right letter at 100% of positions. Its median lead is 6.5, against the stream's 7.4.
- **So zeroing it changes little.** The stream's own lead carries the answer, and all six letters stay right on 98%
  of inputs; the 2% are the few positions not yet decided before MLP2.
- **So resampling it breaks the sort.** It replaces a right vote of size 6.5 with a wrong vote of the same size, which
  outweighs the stream. That's why all six stay right on only 10% of inputs.

In short, MLP2 is a second copy of the decision, at the same strength. Why training produced a duplicate isn't
something these experiments can say.

## Still unknown

- **How the A- and C-neurons read the margins.** It's the step coming in through the position embeddings against
  the counts written by attention, but I haven't traced the input weights of individual neurons.
- **The exact count the layer-1 heads form.** "Letter frequencies over the input slots" fits all the evidence above,
  but I haven't fitted their output against the frequencies directly.
- **Why layer 0 has C-neurons but no A-neurons**, and why the model keeps three redundant heads per layer.

## Data for the walkthrough page

`walkthrough-data.json` (342 KB) holds:
- **One input's full forward pass:** C B A B B C, teacher-forced with its sorted output, so 11 slots. It includes
  every intermediate: embeddings, layer-norm means and variances, Q/K/V, scores and pattern per head, each head's
  output, the MLP before and after GELU, the residual stream after each part, the logit lens after each part, and the
  final logits and probabilities.
- **The experiment results above:** logit lens by step, the resample-ablation table, the top neurons with their
  tables, the neuron families and the switch-off test, the probes, and the layer-1 source test.

The page loads the weights from `gpt-nano-sort-model.json` (llm-viz) and can rerun the model itself.
