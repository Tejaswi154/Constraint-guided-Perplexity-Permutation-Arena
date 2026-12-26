# Constraint-guided-Perplexity-Permutation-Arena


An interactive Streamlit arena and combinatorial optimization benchmark that searches for valid word permutations minimizing **GPT-2 perplexity**—using exact multiset validation, caching, and a custom **Hybrid Warm-Start Simulated Annealing** algorithm.

## 🚀 Features
* **Exact Constraint Validation (`validator.py`):** Guarantees every candidate permutation preserves the exact word multiset (`Counter` integrity—no missing or duplicated words).
* **Cached GPT-2 Scoring (`scorer.py`):** Runs `gpt2` on GPU (with automatic CPU fallback) and caches previously evaluated permutations to avoid redundant forward passes.
* **7 Optimization Algorithms (`solvers.py`):**
  * **Greedy Search** — fast baseline selecting locally low-perplexity continuations.
  * **Beam Search (`k=3`)** — explores top-3 partial sequences at each step.
  * **Local Search** — iterative neighborhood refinement.
  * **Simulated Annealing (SA)** — probabilistic acceptance of worse moves via the Metropolis criterion to escape local minima.
  * **Bigram (`n=2`) & Trigram (`n=3`) N-gram Search** — context-windowed construction.
  * **Hybrid Warm-Start SA (`hybrid_sa_search`)** — combines a strong warm start (`Beam k=3` for `n <= 20`, `Trigram n=3` for `n > 20`) with adaptive Simulated Annealing (40% swap, 35% insertion, 25% 2-opt reversal + stagnation reheat).
* **Interactive Dashboard (`app.py`):**
  * Test on 6 preset Kaggle Santa 2024 puzzles (10–100 words) or enter any custom space-separated words.
  * Side-by-side comparison table, perplexity & model-call bar charts, and CSV export.

## 📊 Benchmark Results (Kaggle Santa 2024 Puzzles)

Perplexity / GPT-2 Calls / Time *(lower perplexity is better; `Valid: True` across all runs)*:

| Puzzle | Words | Greedy | Beam (`k=3`) | Local Search | Sim. Annealing | Bigram (`n=2`) | Trigram (`n=3`) | **`hybrid_sa_search`** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 10 | 595.00 / 9 / 0.81s | 327.80 / 145 / 2.94s | 231.32 / 83 / 1.67s | 235.32 / 120 / 2.33s | 518.43 / 46 / 1.01s | 452.74 / 46 / 0.84s | **205.21** / 240 / 4.77s |
| **1** | 20 | 1083.46 / 19 / 0.37s | 579.84 / 590 / 12.09s | 426.57 / 97 / 1.93s | 500.24 / 144 / 1.75s | 1036.15 / 191 / 2.26s | 1019.66 / 191 / 3.59s | **409.41** / 347 / 7.07s |
| **2** | 20 | 1187.41 / 19 / 0.43s | 502.32 / 590 / 12.05s | 565.93 / 96 / 2.03s | 503.55 / 144 / 3.06s | 1130.49 / 191 / 3.81s | 1274.94 / 191 / 3.86s | **361.83** / 349 / 7.08s |
| **3** | 30 | 1512.82 / 29 / 0.62s | **462.79** / 1204 / 24.80s | 761.72 / 98 / 2.20s | 652.51 / 150 / 2.99s | 1815.63 / 415 / 8.78s | 1103.91 / 415 / 9.31s | 620.52 / 648 / 10.15s |
| **4** | 50 | 630.63 / 49 / 0.51s | 346.46 / 3725 / 70.49s | 631.25 / 101 / 2.00s | 672.41 / 151 / 3.11s | 938.60 / 1226 / 24.66s | 659.95 / 1226 / 25.92s | **344.40** / 1624 / 33.64s |
| **5** | 100 | 724.36 / 99 / 2.04s | **243.14** / 6834 / 152.54s | 563.91 / 101 / 2.30s | 560.68 / 149 / 3.41s | 604.71 / 3928 / 64.28s | 351.23 / 4468 / 92.60s | 351.23 / 5066 / 113.22s |

### Key Takeaways
* **`hybrid_sa_search` wins 4 out of 6 puzzles** (Puzzles 0, 1, 2, and 4), beating Beam Search (`k=3`) on Puzzle 4 with **56% fewer model calls** (1,624 vs. 3,725) and **52% less runtime** (33.64s vs. 70.49s).
* **Trigram (`n=3`) outperforms Bigram (`n=2`)** on 5 out of 6 standalone puzzles and provides a stronger warm-start baseline for larger sequences.

## 📁 Project Structure
```text
├── app.py              # Interactive Streamlit dashboard
├── solvers.py          # Optimization algorithms & CLI benchmark runner
├── scorer.py           # Cached GPT-2 perplexity scorer (GPU/CPU)
├── validator.py        # Multiset permutation integrity checker
├── requirements.txt    # Python dependencies
└── data/               # Puzzle dataset files
