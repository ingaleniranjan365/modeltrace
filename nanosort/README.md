# nanosort

The 3-layer nano GPT that sorts six letters (minGPT demo weights, as shipped with Brendan Bycroft's
[llm-viz](https://github.com/bbycroft/llm-viz), MIT). `nano.py` rebuilds it in numpy with every intermediate kept, and
checks it sorts all 729 inputs. `probe.py` turns off each head and MLP in turn. `walkthrough-data.json` is one full forward pass plus the experiment results, for the walkthrough page. Starting point for a small, fully
explained visual walkthrough before GPT-2. Weights: copy `public/gpt-nano-sort-model.json` from llm-viz here.
