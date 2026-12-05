# Follow-Up Experiments Validation Report (Isolated Run)

**Status:** Executed separately in `experiments/additional_experiments/` without modifying `src/`, `configs/`, `tests/`, `experiments/results/`, `experiments/checkpoints/`, or `presentables1/`. Results await explicit user approval before incorporation into submission documents.

---

## 1. Investigation of Classical MLP 40% Accuracy (`EXP-FOLLOWUP-MLP-DIAGNOSTIC`)

**Script:** `experiments/additional_experiments/mlp_investigation.py`  
**Output:** `experiments/additional_experiments/mlp_investigation_results.json`, `fig_mlp_investigation.png`

### A. Exact Reproduction & Failure Diagnosis (`seed=42`, `hidden=(4,)`, `max_iter=300`)
- **Reproduced scores:** `train_accuracy = 51.5%`, `val_accuracy = 30.0%`, `test_accuracy = 40.0%`, `ROC AUC = 0.4020`, test confusion matrix `[[24, 26], [34, 16]]` (matching `benchmark_comparison.json` identically).
- **Convergence check:** `MLPClassifier` emitted `ConvergenceWarning` at iteration `300` (`converged = False`). Training cross-entropy fell only from `1.0904` to `0.6977` (near binary chance loss $\ln 2 \approx 0.6931$).
- **Hidden-unit state:** `2` of the `4` ReLU hidden neurons were completely dead across all `200` training and `100` test samples (`dead_hidden_units = 2`). Because the PCA features are min–max scaled to $[0, \pi]$ for quantum angle encoding (all non-negative: means `[1.74, 1.55, 1.68, 1.27]`), uncentered positive inputs combined with random Kaiming weights frequently leave narrow 4-unit ReLU layers stuck in dead-unit states.

### B. Multi-Seed & Configuration Sweep (`10` seeds: `42, 0, 1, 2, 3, 7, 11, 21, 99, 123`)

| Configuration | Params | Converged | Dead ReLU Runs | Final Loss (mean) | Test Acc (mean ± sd) | Test [Min, Max] |
|---|---:|:---:|:---:|---:|---:|---:|
| `ReLU (4), Adam lr=0.001, iter=300` **[Repo Baseline]** | 25 | 0/10 | 9/10 | 0.5700 | `61.7% ± 20.1%` | `[40.0%, 99.0%]` |
| `ReLU (4), Adam lr=0.001, iter=1000` | 25 | 3/10 | 9/10 | 0.3044 | `85.2% ± 19.2%` | `[46.0%, 100.0%]` |
| `ReLU (4), Adam lr=0.001, iter=3000` | 25 | 10/10 | 7/10 | 0.2199 | `89.3% ± 20.7%` | `[46.0%, 100.0%]` |
| `ReLU (4), Adam lr=0.01, iter=1000` | 25 | 10/10 | 7/10 | 0.0900 | `95.0% ± 15.0%` | `[50.0%, 100.0%]` |
| `ReLU (4), L-BFGS, iter=1000` | 25 | 10/10 | 10/10 | 0.1474 | `89.7% ± 19.9%` | `[50.0%, 100.0%]` |
| `Tanh (4), Adam lr=0.001, iter=300` | 25 | 0/10 | 0/10 | 0.4865 | `76.7% ± 19.4%` | `[43.0%, 98.0%]` |
| `Tanh (4), Adam lr=0.001, iter=2000` | 25 | 10/10 | 0/10 | 0.0916 | **`98.8% ± 2.4%`** | `[93.0%, 100.0%]` |
| `ReLU (4) + StandardScaler, iter=300` | 25 | 0/10 | 1/10 | 0.5114 | `71.5% ± 18.3%` | `[49.0%, 98.0%]` |
| `ReLU (4) + StandardScaler, iter=2000` | 25 | 10/10 | 2/10 | 0.0641 | **`100.0% ± 0.0%`** | `[100.0%, 100.0%]` |
| `ReLU (8), Adam lr=0.001, iter=2000` | 49 | 10/10 | 8/10 | 0.0586 | `98.9% ± 3.0%` | `[90.0%, 100.0%]` |
| `ReLU (16), Adam lr=0.001, iter=2000` | 97 | 10/10 | 10/10 | 0.0424 | `99.8% ± 0.6%` | `[98.0%, 100.0%]` |
| `ReLU (8, 4), Adam lr=0.001, iter=2000` | 81 | 8/10 | 8/10 | 0.0857 | `99.9% ± 0.3%` | `[99.0%, 100.0%]` |

**Conclusion for Experiment 1:**  
The recorded `40%` MLP accuracy is **not a reliable classical baseline**. It was caused by two interacting setup defects—not lack of 25-parameter model capacity:
1. **Severe undertraining (`max_iter=300`, `lr=0.001`):** `0/10` seeds converged within 300 iterations across all tested Adam `lr=0.001` architectures, and `seed=42` specifically happened to be the worst of the 10 seeds (`40.0%` vs. `61.7%` mean, up to `99.0%`). Even with `max_iter=3000`, `seed=42` stalled early at iteration `357` (`loss=0.6914`, `46.0%` test acc).
2. **Configuration mismatch on `[0, π]` uncentered inputs:** With the **exact same 25 parameters (`hidden=(4,)`)**, zero-mean standardization (`StandardScaler`) yields **`100.0% ± 0.0%`** test accuracy across all `10/10` seeds, and replacing `ReLU` with smooth `tanh` yields **`98.8% ± 2.4%`** (`seed=42` reaches `100.0%` under `StandardScaler`, `tanh`, `lr=0.01`, or `L-BFGS`).

---

## 2. Random Search vs. Evolutionary Search (`EXP-FOLLOWUP-RANDOM-VS-EVOLUTIONARY`)

**Script:** `experiments/additional_experiments/random_vs_evolutionary.py`  
**Output:** `experiments/additional_experiments/random_vs_evolutionary_results.json`, `fig_random_vs_evolutionary.png`  
**Protocol:** Exact `ArchitectureSpace`, `COBYLA maxiter=25`, `Medium_Noise` (`1,024` shots), fitness $F = 0.5P - 0.3C + 0.2R$. Compared Evolutionary Search (`pop_size=6, max_generations=3, elite_count=2`) vs. Random Search (`budget = 9` unique architectures) across **5 seeds** (`42, 7, 19, 101, 2026`).

| Seed | EA Winner@9 (ID / Gen / Eval#) | EA@9 Fitness | EA Full 3-Gen (Evals / Time) | RS@9 Winner (ID / Eval#) | RS@9 Fitness | RS@9 Time | Winner (at 9 & 3-Gen) |
|---:|---|---:|---|---|---:|---:|---|
| `42` | `arch_4169ee9360` (Gen 1, #3; CX=1, d=10, test=88%) | `0.6150` | `0.6150` (9 evals, 224.1s) | `arch_b8b106693b` (#7; CX=0, d=5, test=97%) | **`0.6565`** | 221.8s | **Random** (`+0.0415`) |
| `7` | `arch_5044c7e486` (Gen 1, #3; CX=0, d=5, test=83%) | **`0.6350`** | `0.6350` (13 evals, 245.9s) | `arch_26b75f752a` (#5; CX=3, d=8, test=95%) | `0.6241` | 203.6s | **Evolutionary** (`+0.0109`) |
| `19` | `arch_de427aebd7` (Gen 1, #3; CX=2, d=8, test=72%) | **`0.6493`** | `0.6493` (7 evals, 132.3s) | `arch_413960d6a4` (#5; CX=1, d=8, test=87%) | `0.6355` | 180.1s | **Evolutionary** (`+0.0138`) |
| `101` | `arch_d60f8d1c99` (Gen 1, #4; CX=4, d=8, test=90%) | `0.6227` | `0.6227` (9 evals, 239.8s) | `arch_f18d79a909` (#9; CX=6, d=9, test=100%) | **`0.6263`** | 186.5s | **Random** (`+0.0036`) |
| `2026` | `arch_e3e8eda56a` (Gen 1, #3; CX=0, d=7, test=66%) | `0.6457` | `0.6457` (10 evals, 242.8s) | `arch_b2870cc8d7` (#6; CX=0, d=7, test=66%) | `0.6457` | 197.9s | **Tie** (`0.0000`) |

### Aggregate Across 5 Seeds

| Metric | Random Search (`budget = 9`) | Evolutionary Search (`first 9 unique`) | Evolutionary Search (`full 3 gens`) |
|---|---:|---:|---:|
| **Best Validation Fitness $F(A)$** | **`0.6376 ± 0.0121`** | `0.6335 ± 0.0131` | `0.6335 ± 0.0131` |
| **Runtime (seconds)** | `198.0 ± 14.5 s` | `195.3 ± 40.8 s` | `217.0 ± 43.0 s` |
| **Unique Evals Used** | `9.0 ± 0.0` | `8.6 ± 0.8` | `9.6 ± 2.0` (range `7–13`) |
| **CX Gates (Selected)** | `2.0 ± 2.3` (`0–6`) | `1.4 ± 1.5` (`0–4`) | `1.4 ± 1.5` (`0–4`) |
| **Circuit Depth (Selected)** | `7.4 ± 1.4` | `7.6 ± 1.6` | `7.6 ± 1.6` |
| **Held-Out Test Acc (`maxiter=25`)** | **`89.0% ± 12.3%`** | `79.8% ± 9.3%` | `79.8% ± 9.3%` |
| **Head-to-Head (`EA vs RS`)** | `2 wins, 1 tie, 2 losses` | `2 wins, 1 tie, 2 losses` | `2 wins, 1 tie, 2 losses` |
| **Improved beyond Gen 1 (`6` random)** | — | `0 / 5` (`0%`) | `0 / 5` (`0%`) |

**Conclusion for Experiment 2:**  
Under the small `pop_size=6, max_generations=3` budget, **evolutionary operators (tournament selection, crossover, mutation) show no measurable advantage over 9-sample random search**:
- In **5 out of 5 seeds**, the evolutionary winner was already sampled randomly inside **Generation 1** (eval index #3 or #4); Generations 2–3 improved over Generation 1 in **0/5 seeds**, even when expanding up to 13 unique evaluations (`Seed 7`).
- Mean best validation fitness of Random Search (`0.6376 ± 0.0121`) slightly exceeded Evolutionary Search (`0.6335 ± 0.0131`), with `2` EA wins, `2` RS wins, and `1` tie. With small population size (`6`), `tournament_size=3`, and `elite_count=2`, diversity collapses into elite copies before genetic recombination explores better regions.

---

## 3. Accuracy-versus-Complexity VQC Comparison (`EXP-FOLLOWUP-ACC-VS-COMPLEXITY`)

**Script:** `experiments/additional_experiments/accuracy_vs_complexity.py`  
**Output:** `experiments/additional_experiments/accuracy_vs_complexity_results.json`, `fig_accuracy_vs_complexity.png`  
**Protocol:** Standardized `maxiter=35`, `random_seed=42`; cross-checked all metrics against saved `benchmark_comparison.json` (`EXP-BENCH-20261120`) and added uniform Medium-Noise scalar fitness $F(A)$.

| Model | Val Acc | Test Acc | CX Gates | Depth | Total Gates | Params | $C(A)$ | $F(A)$ (`Med Noise`) | Pareto Non-Dominated (`Acc ↑, CX ↓, Depth ↓`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Fixed Shallow VQC** | `100.00%` | **`99.00%`** | `3` | **`6`** | **`15`** | **`8`** | **`0.1100`** | **`0.6670`** | **Yes** (Most accurate, shallowest, fewest gates, highest $F$) |
| **Fixed Standard VQC** | `98.33%` | `95.00%` | `6` | `12` | `34` | `24` | `0.2200` | `0.6223` | No (Dominated by Shallow) |
| **Fixed Deep VQC** | `93.33%` | `92.00%` | `16` | `27` | `60` | `40` | `0.5367` | `0.5057` | No (Dominated by Shallow & Standard) |
| **Search-Selected (`arch_4169ee9360`)** | `88.33%` | `90.00%` | **`1`** | `10` | `37` | `32` | `0.1167` | `0.6067` | **Yes** (Minimal CX gate count only) |

**Conclusion for Experiment 3:**  
- **Transparent tradeoff:** `arch_4169ee9360` minimizes two-qubit entangling exposure (**`1` CX gate**, an `83.33%` reduction vs. Fixed Standard VQC's `6` CX gates and `66.67%` fewer CX gates than Fixed Shallow's `3` CX), making it Pareto non-dominated strictly on CX minimization.
- **Not the most accurate or shallowest:** Fixed Shallow VQC is strictly superior on **test accuracy (`99.00%` vs. `90.00%`)**, **circuit depth (`6` vs. `10`)**, **total logical gates (`15` vs. `37`)**, **trainable parameter count (`8` vs. `32`)**, **combined complexity penalty (`0.1100` vs. `0.1167`)**, and **standardized validation fitness (`0.6670` vs. `0.6067`)**. Evolutionary search missed Fixed Shallow VQC only because the 9-candidate search sample never evaluated `n_layers=1, ('ry',), linear`.
