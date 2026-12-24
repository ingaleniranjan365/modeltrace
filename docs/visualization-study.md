# Visualising a language model: what the two references do, and our plan

Studied on 24 Dec by clicking through both sites (and reading Bycroft's source, which is MIT-licensed on GitHub).

## 1. bbycroft.net/llm (Brendan Bycroft)

**What you see**
- The whole model is drawn as a 3D column, read from top to bottom: tokens, then embeddings, then each transformer block, then the output.
- Every tensor is a slab of cells, and each cell is one real number:
  - weights are blue-grey;
  - values being computed are green;
  - "aggregates" (layer-norm mean/σ, softmax sums) are small strips.
- Weights sit beside the data they act on, so a matrix multiply looks like a row meeting a column.

**How you move through it**
- The left panel is a book in chapters: Introduction, Preliminaries, Embedding, Layer Norm, Self Attention, Projection, MLP, Transformer, Softmax, Output.
- A table-of-contents diagram highlights where you are.
- Each paragraph has its own small timeline, with play/pause and a scrub bar. Continue (or Space) plays the next one.
- The camera flies on rails to whatever the paragraph is about. Example: "focus on one head" zooms to head 2 of layer 0 and fades the rest.
- A dotted timeline down the far left jumps anywhere in the book.

**The deep part**
- Hover any cell and a tooltip appears, e.g. `t: 4, a: 8 → bias + dot(row, column) = -0.15`.
- At the same moment the exact row of the weight matrix and the column of input it came from light up, with lines drawn to them. Every number can be traced to the numbers that made it.
- Animations show a dot product being done: cells pair up, multiply, collapse into a sum, the bias is added, and the result moves into place.
- Text and 3D are linked both ways. Hovering the V vectors highlights the words "Value vector" in the text, and coloured words in the text point at blocks in the scene.

**Model choice**
- It teaches on nano-gpt: 85,584 parameters, 3 layers, 3 heads, 48 dimensions. Its only job is sorting six letters (A/B/C), e.g. CBABBC → ABBBCC.
- The model actually runs in the browser.
- Buttons switch to GPT-2 small, GPT-2 XL and GPT-3 to show scale; nano-gpt shrinks to a speck beside them.

**What it doesn't do**
- It never says why the model gives its answer, e.g. how this network actually sorts. It shows what is computed, not what the computation means.

## 2. llm-visualized.com

**What you see**
- A real GPT-2 small forward pass on "Can machines think?", in 3D (Three.js, black background).
- Weight matrices are drawn as prisms: token embeddings blue, position embeddings green, W_Q blue, W_K green, W_V red, output projection purple, MLP orange, layer norm white.
- Small coloured vectors fly through them, layer by layer, for all 12 heads.

**Panels and controls**
- An equations panel shows the formula for the current step, coloured to match the scene, e.g. `H_i = softmax(Q_i K_iᵀ/√d_h + M) V_i`.
- A "parameters used" counter climbs as the pass goes.
- Click anything for a Selection panel:
  - its name;
  - a 3D thumbnail;
  - its own equation, with the surrounding one greyed;
  - its shape and parameter count;
  - three plain-English paragraphs on what it's for;
  - "View in 2D / matrix form";
  - "Copy context to ask" (copies a prompt about it for an AI assistant).
- Clicking a token chip (bottom-left) explains that token (ID, position, lookup).
- **Skip options:** skip this layer, skip to the end of the pass, skip to the next generated token, skip to the last pass.
- **Settings:** equations overlay, KV-cache mode (prefill / reuse / decode), dev mode (shows the sampled numbers behind a vector's colours), speed, brightness.

**The 2D view**
- **Overview:** the 12 blocks drawn left to right as a circuit diagram, showing the residual line, layer-norm pills, 12 stacked heads, the output projection and the MLP.
- **Zooming:** scroll to zoom. The residual line becomes coloured strips of real values.
- **Head detail:** click a head to open it as a worked equation laid out like a diagram, with every operand labelled with its shape:
  - x_ln (4,768) × W_q (768,64) + b_q = Q (4,64)
  - (Q × Kᵀ)/√d_head = A_pre (4,4)
  - softmax(A_pre + M_causal) = A_post
  - A_post × V = H (4,64)
- **Linked hover:** hover one cell of A_post, e.g. a score of 0.95 from "Can" to "machines". The matching Q row, K column, A_pre cell and both token chips light up together.
- Every view is a shareable URL (layer, head, stage).

**What it doesn't do (its author says so on the info page)**
- A vector's colour comes from sampling one value every 64 dimensions, which is arbitrary.
- The author suggests the logit lens would make the colours mean something.
- There is no step-by-step text, and nothing on why an answer comes out.

## 3. What's common, and the gap

Both are excellent at how. A number can be traced to its inputs, and the equations sit next to the picture. Neither answers the question an engineer asks next: which parts made this answer, and what happens if I turn one off. That's modeltrace's angle. Our version should keep their depth (every cell real and traceable, math beside the picture, a guided walkthrough) and add explainability on top:
- what the model "would say" at each layer (logit lens), so colour means something;
- turning any head or MLP off and watching the answer change, live;
- a plain explanation of the mechanism, backed by those experiments.

## 4. Start small: the same nano sorting model

The tiny model fits our machines, so we start where Bycroft did, with the exact nano-gpt weights he ships.

**Done so far**
- I rebuilt it in plain numpy, keeping every intermediate value.
- It sorts all 729 possible six-letter inputs correctly, which shows the rebuild matches.
- First explainability probe: turning off one part at a time, measured over all 729 inputs.

| Part turned off | Inputs still sorted |
|---|---|
| Layer 0 MLP | 58% (the most important part) |
| Layer 0 heads | 92–98% each |
| Layer 1 MLP | 95% |
| Layers 1–2 parts | 98–100% each |

So most of the sorting work happens early, and the later layers barely matter one at a time. Working out exactly how it sorts is the first real research step.

**Plan for the small version** (days, in iterations)
1. Reverse-engineer how nano-gpt sorts:
   - which head counts the A's and B's;
   - how the output position is tracked;
   - what MLP0 computes.

   Each claim gets an ablation or patching proof, as in modeltrace.
2. Build the page, with the model running live in the browser (it's 85k parameters, so no server and no GPU):
   - every tensor as real cells;
   - hover a cell to see its formula with the actual numbers and the cells it came from;
   - a 2D equation view per head, linked to the 3D;
   - chapters that walk through one input.
3. Add the explainability layer:
   - a switch on every head and MLP that reruns the model and shows the sort break;
   - the logit lens on every layer;
   - a "how it sorts" chapter that shows the circuit.
4. You study it and we iterate. Only then move to GPT-2 small, using real data exported on your Mac.

**Compute:** nothing extra needed for the small version. GPT-2 small also runs fine on your Mac. GCP only comes in if we later go to much bigger models.
