# Results

Dated, including what didn't work. Feature labels are Neuronpedia's generated explanations: hypotheses.

## 23 Dec 2026: first traces on GPT-2 small

**Setup:** `experiments/first_traces.py`. GPT-2 small with the `gpt2-small-res-jb` residual-stream SAEs (all 12
layers). It ran on an Intel Mac CPU with torch 2.2.2. The first load, including downloads, took 15 minutes.

**Method:** for each prompt, the five features with the largest positive attribution to the model's top prediction
were switched off. The drop in that token's probability is compared with switching off five random active features at
the same layers, over 10 controls.

| Prompt | Model's top prediction | Top features (labels are hypotheses) | p before → after | Random features | Top token after |
|---|---|---|---|---|---|
| The Eiffel Tower is in the city of | " London" 0.081 (" Paris" 0.069 second) | five "specific cities" features, layers 7 to 11 | 0.081 → 0.007 | +0.04 (rose) | " Paris" |
| When Mary and John went to the store, John gave a drink to | " Mary" 0.677 | "to + verb" (L2), "giving something to someone" (L6), "name followed by a capitalised word" (L11), and two unclear ones | 0.677 → 0.004 | −0.02 | "," |
| The capital of Japan is | " home" 0.082 (" Tokyo" not in top 5) | "places or locations" (L11), "geographical features" (L10) | 0.082 → 0.009 | +0.01 | " now" |
| 1, 2, 3, 4, | " 5" 0.953 | "numerical sequences and list items" (L7), "sets of numbers" (L9), plus three labelled as captions or formatting | 0.953 → 0.050 | −0.02 | " 1" |

How much of each layer the SAEs leave unexplained: under 1% in the first layers, rising to 5 to 14% in layers 8 to
11.

### What it shows

- **The machinery works end to end on a real model.** Traces, Neuronpedia labels and proofs ran on a laptop CPU.
- **GPT-2 small is often wrong, and the trace shows how.** On the Eiffel Tower prompt it prefers London, narrowly. The
  features driving that answer are generic "a city goes here" features, not Paris-specific ones. Switching them off
  makes Paris the top answer, which suggests the Eiffel-to-Paris knowledge sits elsewhere and loses to a generic city
  prior. That's a hypothesis worth a targeted trace (`--target " Paris"`).
- **In every case, switching off the top five features collapsed the prediction.** Switching off five random active
  features barely moved it.

### Caveats, and what to fix next

- **The control is weak.** The chosen features were selected *because* they have the largest attribution, so they're
  expected to matter more than random ones. Beating random is necessary, not sufficient. Next:
  1. a control matched on activation size;
  2. a specificity test: switching the "city" features off should hurt city prompts and not the number prompt;
  3. choose features on some prompts and test them on new ones.
- **Removing early-layer features can break everything downstream.** On the Mary/John prompt, two of the five are in
  layers 2 and 3, and the top token after removal is a comma. Part of that drop may be "broke the sentence", not
  "removed the name-mover". Next: restrict to later layers, and patch from a corrupted prompt (the standard test for
  this task).
- **Several labels are generic or odd:** "captions or headings" on a counting prompt; "providing solutions or relief"
  on Mary/John. Labels are hypotheses; these look wrong or too broad.
- **Four prompts on a small model** prove nothing general. This run was a check that the pipeline works.
