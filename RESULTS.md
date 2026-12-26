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

## 23 Dec 2026, evening: the indirect-object circuit by patching

**Setup:** `experiments/ioi_patching.py`, GPT-2 small, 24 prompt pairs from 4 templates. Clean: "When Emma and Alice
went to the store, Alice gave a drink to" (right answer Emma). Corrupted: three new names, so no right answer. The
metric is logit(right name) − logit(wrong name). The model gets 20 of 24 clean prompts right. The logit difference
is 3.33 on clean prompts and −0.31 on corrupted ones.

**Result: it reproduces the published circuit (Wang et al. 2022).**

- **Heads:** patching one head at a time, 10 of the top 12 heads are in the paper's circuit.
  - The two strongest are the paper's main name movers, **9.9** (recovers 132% of the gap) and **9.6** (75%).
  - Then come backup name movers (10.6, 10.10) and S-inhibition heads (8.10, 8.6, 7.9).
- **Negative heads:** the most negative heads are the paper's negative name movers, **10.7** (−107%) and **11.10**.
- **Attention:** from the last token, 9.9 and 9.6 look mostly at the indirect object (0.69 and 0.59 of their
  attention), as name movers should. 8.6 and 8.10 look at the repeated name (0.76 and 0.42), as S-inhibition heads
  should.
- **Not in the paper's list:** 9.8 is strongly negative (−57%) and looks mostly at the subject. Worth a closer look.
- **Residual stream:** the answer reaches the last token only at layers 10 and 11.

**Caveats:**
- **The first two name columns of the residual table are an artefact.** With three new names, patching those
  positions swaps the names themselves. A cleaner corruption, changing only the repeated name, is queued (`ioi_patching_s2`).
- Single-head patching misses heads that only matter together, and backups that take over.
- 24 pairs is small; the paper used hundreds.

## 23 Dec 2026, evening: stronger proofs

**Setup:** `experiments/stronger_proofs.py`, GPT-2 small with `gpt2-small-res-jb`. It answers the caveats from the
morning run.

1. **Matched controls.** The top 5 features beat all 20 controls in each case (p = 0.048, the smallest possible with 20
   controls). Each control switches off features of about the same activation instead of random ones. On the
   Eiffel and Japan prompts, removing same-size features on average *raised* the prediction. Large features at the
   last token often hold the prediction back, and the chosen features are the ones that push it.
2. **Later layers only.** On Mary/John, using only layers 6 to 11, the drop is **0.68 → 0.32**, not 0.68 → 0.004, and
   the top token becomes " them", not a comma. So **much of the morning's collapse came from breaking the sentence
   early**. The later-layer features still matter more than every matched control. The other three prompts' top
   features were already in later layers, so they're unchanged.
3. **Specificity.** One prompt's features switched off on another prompt do nothing (0.00 off the diagonal, 0.91 to
   0.99 on it). This is a weak test, though: most of those features aren't active on the other prompts at all.
4. **Held out: strong evidence for general "a city goes here" features.**
   - Eight features appear in the top 10 of at least 3 of the 6 training landmark prompts. Five of them appear in 5 or
     6 of the 6, at layers 7 to 11.
   - Switched off together, they cut the top prediction by **82 to 99% on six new landmark prompts**. That includes
     correct answers such as Sydney (0.40) and San [Francisco] (0.51).
   - They cut it by **0% on four unrelated prompts**: counting, Mary/John, "the opposite of hot", "poured the milk
     into her".
   - Afterwards the top token is always " the".
   - Reading: these features encode the *slot* ("the next word is a city name"), not *which* city.
5. **Eiffel Tower: why London.** The top five features for Paris and for London are the same five generic city
   features. Each pushes London about twice as hard as Paris (e.g. L7:22064: +2.27 to London, +1.08 to Paris).
   Switching them off leaves Paris on top (0.028 against London's 0.007). No Paris-specific feature shows up among the
   top features at the last token. The Eiffel → Paris knowledge must arrive some other way: through attention to the
   landmark tokens, through MLPs, or through the part of the activation the SAEs miss. `city_recall` is queued to look.

**Caveats:**
- Attribution is a first-order estimate.
- Features are switched off at the last token only.
- The matched-control column of the held-out table is hard to read: a shared feature that isn't active on a prompt
  gets controls matched to zero activation.
- Small prompt sets.

## 23 Dec 2026, night: IOI again, with a cleaner corruption

**Setup:** `experiments/ioi_patching_s2.py`. This time the corrupted prompt changes only the repeated name: "…, Emma
gave a drink to" in place of "…, Alice gave a drink to". So the right answer flips and every other token is identical.
The logit difference is +3.33 on clean prompts and −2.96 on corrupted ones.

**Result: the textbook picture, clearly.**

- **Residual stream:** the information sits at the repeated name (S2: recovery 1.00) through layer 6. It starts moving at
  layer 7 (S2 0.95, last token 0.03) and layer 8 (0.76 and 0.35), and has moved to the last token by layer 9 (0.12 and
  0.96).
- **Heads:** all 12 of the top 12 are in the published circuit. With only S2 changed, the heads that matter are the
  ones that process the repeated name:
  - induction heads 5.5 and 6.9;
  - the duplicate-token head 3.0;
  - S-inhibition heads 8.6, 8.10, 7.9 and 7.3;
  - then name movers 9.9 and 10.0.
- **Negative heads:** the negative name movers 10.7 and 11.10 again.
- **Compared with the first corruption:** together the two runs separate the circuit's two halves. The first (all
  three names new) highlighted the name movers, which copy the answer. This one highlights the heads upstream, which
  work out which name is repeated.

**Caveat:** 24 prompt pairs, single-head patching.

## 23 Dec 2026, night: where GPT-2 small recalls a landmark's city

**Setup:** `experiments/city_recall.py`, 8 landmark prompts. Three views:
- **logit lens:** each layer read as the answer;
- **direct logit attribution:** each head's and MLP's push on right minus rival city;
- **attention** from the last token.

**Results:**

- **The city appears late.** At the start of layer 9 the right city ranks 30th or lower on 6 of 8 prompts. By the
  start of layer 10 it's in the top 5 on 7 of 8 (Acropolis by layer 11). It's recalled in the last three layers.
- **Kremlin: the model knows Moscow, then overrides it.**
  - The logit lens has Moscow at rank 1 at layers 10 and 11.
  - The last MLP (layer 11) then pushes −2.58 towards Sochi, and the model answers Sochi (0.18 vs Moscow 0.03).
  - Brandenburg Gate shows the same pattern, milder (layer 11 MLP −0.72 towards Cologne).
  - A late layer overriding a correct earlier answer is a known pattern in the literature.
- **Eiffel: no single strong push.** The pushes are small and spread over MLPs (+0.34, +0.28, +0.26…). That fits the
  stronger-proofs result: there's no Paris-specific feature at the last token, and the generic city prior decides
  it.
- **Head 9.8 shows up again.**
  - From the last token it looks at the landmark (65 to 92% of its attention), and it pushes the right city on
    Colosseum (+0.72), Kremlin (+1.17) and Acropolis (+0.42).
  - It pushes the wrong way on Eiffel (−0.18).
  - In IOI, the same head pushed the wrong name and looked at the subject.
  - **Hypothesis:** 9.8 moves information about whatever entity it looks at. That helps when it looks at the landmark
    and hurts when it looks at the subject. `head_9_8` is queued to test this by switching heads off.

**Caveats:**
- Direct attribution misses indirect effects.
- The logit lens is noisy in GPT-2's early layers.
- Only first tokens are compared (" San", " New").
- 8 prompts.

## 23 Dec 2026, night: head 9.8

**Setup:** `experiments/head_9_8.py`. Each of the 36 heads in layers 8 to 10 is switched off on its own (output zeroed).
The tests are 12 landmark prompts and 16 indirect-object prompts. The measure is the change in logit difference (right
minus rival).

**Result: it supports the hypothesis.**
- Removing **9.8** hurts the landmark prompts more than all but one head: −0.22, ranked 2nd of 36.
- On the indirect-object prompts, removing 9.8 **helps** (+0.14, ranked 5th of 36 for helping).
- Per prompt it's mixed: removing it hurts Colosseum (−0.63) but helps Eiffel (+0.42), matching the direct attribution
  seen earlier.
- **8.11** shows the same pattern, more strongly: −0.45 on landmarks and +0.16 on indirect-object prompts. It deserves
  the same look.

**Caveats:**
- Zeroing a head is harsher than mean-ablation. Removing name mover 9.6 *helped* the indirect-object prompts (+0.47),
  which is a sign of off-distribution effects or backup heads compensating.
- Removing 9.9 barely changed them (+0.02), consistent with the backup name movers the paper describes.
- 12 + 16 prompts.
- **Next:**
  1. mean-ablation;
  2. patching on landmark pairs;
  3. what 9.8 and 8.11 write: which tokens their outputs promote.

## 24 Dec 2026: heads 9.8 and 8.11, mean-ablation and what they write

**Setup:** `experiments/heads_write.py`. Each head's output is replaced by its average over a reference set of
landmark and indirect-object prompts (gentler than zeroing). Name movers 9.9 and 9.6 and two other layer-9 heads are
the comparisons. Then each candidate head's output at the last token is read through the unembedding, to see which
tokens it promotes.

**Mean-ablation confirms the pattern**:

| Head | Landmarks | Indirect object |
|---|---|---|
| 9.8 | −0.31 | +0.14 |
| 8.11 | −0.47 | +0.16 |
| 9.2 (comparison) | −0.01 | +0.01 |
| 9.5 (comparison) | 0.00 | −0.13 |
| 9.9 (name mover) | −0.01 | −0.19 |
| 9.6 (name mover) | +0.01 | +0.41 |

Numbers are the change in logit difference, right − rival, when the head is mean-ablated.

- **9.8 and 8.11 help the landmark answers and slightly hurt the indirect-object ones.** The two comparison heads do
  neither.
- **One oddity:** mean-ablating name mover 9.6 *helps* the indirect-object answers, as zeroing did. That needs
  explaining before we trust single-head ablations of name movers.

**What 9.8 writes: things associated with the entity it attends to.**

- **Sydney Opera House:** Sydney (ranked 1st of 50,257 tokens), NSW, Melbourne, Canberra.
- **Brandenburg Gate:** Germany, Merkel, Bundesliga.
- **Golden Gate Bridge:** BART, California, Sacramento.
- **Times Square:** NYPD, MTA, Brooklyn, Bronx.
- **Colosseum:** Inquisition, Cardinal, Rome (5th).
- **Eiffel Tower:** Amsterdam, Barclays, Canary [Wharf]. London ranks 14th, Paris 54th. That helps explain why 9.8
  pushed London over Paris on this prompt, and why GPT-2 small says London.
- **On the indirect-object prompts, it writes associations of the names:**
  - Anna → Elsa, Frozen, Kristoff;
  - Kate and David → English and Irish places.

  That's what you'd expect from a head that copies "facts about the attended name". It's useless for picking the
  indirect object, and it pushes the subject's name up (Anna ranks 6th when Anna is the wrong answer).

**What 8.11 writes:**
- On landmarks, country and culture associations: Berlin and Germany for Brandenburg; Sydney for the Opera House;
  French tokens (É, Emmanuel, Macron) for the Eiffel Tower.
- On every indirect-object prompt, the *setting*: store, storefront, warehouse.

So 8.11 looks like it moves attributes of whatever the prompt is about, which needn't be the person.

**Reading:** these look like *attribute movers*. They read an entity from earlier in the prompt and write what's
associated with it into the last position. That helps factual recall and is noise for the indirect-object task. It
fits Geva et al. (2023, "Dissecting Recall of Factual Associations"), who describe attention heads in upper layers
extracting attributes from the subject. We haven't checked yet whether 9.8 and 8.11 are heads they name.

**Caveats:**
- Reading a head's output straight through the unembedding ignores later layers.
- The reference mean is one choice.
- 12 landmark prompts and 16 indirect-object prompts.
- **Next:**
  1. a path-patching test (does 9.8's effect go through the final position directly?);
  2. more entity types (people → profession, company → founder) to see whether "attribute mover" generalises;
  3. compare with Geva et al.'s named heads.

## 26 Dec 2026: attribution patching, one backward pass for every head

**Setup:** `experiments/attribution_patching.py`. Activation patching (the ground truth) copies one head's clean output
into the corrupted run: 144 extra forward passes per prompt. Attribution patching estimates every head at once with one
backward pass on the corrupted run: (clean output − corrupted output) · d(metric)/d(output). Same IOI prompts as before,
24 pairs per corruption, both corruptions. Both are shown as recovery (1.0 = restores the whole logit difference).

| Corruption | Pearson, 144 heads | Rank correlation | Same top 12 | Time: activation vs attribution |
|---|---|---|---|---|
| s2 (only the repeated name changes) | 0.98 | 0.98 | 11 of 12 | 213 s vs 15 s |
| abc (three new names) | 1.00 | 0.99 | 12 of 12 | 206 s vs 14 s |

- **On IOI in GPT-2 small, one backward pass recovers the patching map almost exactly**, 14× faster on the Mac. The
  speed-up grows with the number of components scored (every neuron, or every head at every position, would cost
  thousands of forward passes and still one backward pass).
- **Where it's off most:** the strongest effects. Name mover 9.9 on s2 (0.22 measured, 0.35 estimated) and
  S-inhibition head 8.6 (0.36 against 0.45). That's expected from a straight-line estimate: big changes are where the
  curve bends. The ranking is still right.
- **Head 9.8 again:** on the abc corruption it is the 5th-largest effect, −0.57 by both methods, and it isn't in the
  published circuit. It pushes the wrong way, as 9.8 did in the earlier ablations.
- **Use in modeltrace:** attribution patching as the first pass (all components, one backward pass), then activation
  patching only on the top few to confirm. That is how the published circuit-discovery work uses it too.

Data: `results.json` from the run (the Mac's research-runs folder, 20261226-1600). Also run the same day:
`experiments/export_backward_ioi.py`, one training-style backward pass on the IOI sentence (loss 3.64; " Mary" at
68%), drawn as the cover of the training blog post.
