# Phase 4 Report — Evolutionary Search vs. Fair Random-Search Baseline

**Implementation:** `src/optimization/random_search.py` (`RandomSearchEngine`, `RandomSearchResult`)  
**Benchmark Script:** `scripts/run_search_comparison.py`  
**Results Artifacts:**
- `experiments/results/improvements/random_search_results.json`
- `experiments/results/improvements/evolutionary_search_multiseed.json`
- `experiments/results/improvements/search_comparison_summary.json`
- `experiments/figures/improvements/search_comparison.png`, `experiments/figures/improvements/search_seed_variability.png`

*(Preserved historical `EXP-SEARCH-4169EE9360` in `experiments/results/search_history.json` untouched.)*

---

## 1. Fair Experimental Protocol

Both `EvolutionarySearchEngine` and `RandomSearchEngine` used identical:
- **Dataset Partition:** Balanced `200 / 60 / 100` (train/val/test), `4` training-fitted PCA features scaled to `[0, π]`.
- **Architecture Space:** `ArchitectureSpace` (`4` qubits, `1–5` layers, `6` rotation gate sets, `4` entanglement topologies, frequencies `(1, 2)`, `RY` feature map, parity measurement).
- **Fitness Objective & Normalization:** `F(A) = 0.50*Acc_val(A) - 0.30*C(A) + 0.20*R(A)` (`max_depth=50`, `max_cx_gates=30`, `C(A)` and `R(A)` clipped to `[0, 1]`).
- **Noise Evaluation:** Qiskit Aer `Medium_Noise` (`p1q=0.001, p2q=0.010, pmeas=0.015`, `1,024` shots) on validation data.
- **Training Budget:** COBYLA `maxiter=25`, `training_seed = SeedManager(seed).derive_seed("vqc_evaluator")`.
- **Cache Isolation:** Each `(seed, method)` run used a separate `ArchitectureEvaluator` instance so neither method received cross-method cached evaluations or biased wall-clock timing.
- **Matched Primary Budget:** `9` unique candidate evaluations (`RandomSearchEngine(max_unique_evaluations=9)` vs. `EvolutionarySearchEngine(pop_size=6, max_generations=3, elite_count=2)` evaluated at its first `9` unique candidates AND at full 3-generation completion).
- **Search Seeds:** `[42, 123, 2024, 2025, 2026]` (no cherry-picking).

---

## 2. Seed-by-Seed Results (`maxiter = 25`)

| Seed | Method | Best Arch ID | Gen / Evals | Best Fitness $F(A)$ | Val Acc | Test Acc (`maxiter=25`) | Depth | CX Gates | Total Gates | Params | Runtime (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | **Evolutionary** (`@9` & `3gen`) | `arch_4169ee9360` | `Gen 1` (`9` uniq, `9` hits) | `0.6150` | `90.0%` | `88.0%` | `10` | `1` | `37` | `32` | `309.9` |
| `42` | **Random Search** (`@9`) | `arch_21db4e0554` | `#9` (`9` uniq, `0` hits) | **`0.6587`** | `100.0%` | `93.0%` | `11` | `1` | `41` | `36` | `208.4` |
| `123` | **Evolutionary** (`@9` & `3gen`) | `arch_a27bc05dd9` | `Gen 2` (`8` uniq, `10` hits) | `0.6115` | `93.3%` | `58.0%` | `16` | `0` | `64` | `60` | `275.4` |
| `123` | **Random Search** (`@9`) | `arch_41cf1dd8b7` | `#9` (`9` uniq, `0` hits) | **`0.6367`** | `93.3%` | `94.0%` | `10` | `0` | `40` | `36` | `270.8` |
| `2024` | **Evolutionary** (`@9` & `3gen`) | `arch_663bac4bf6` | `Gen 1` (`8` uniq, `10` hits) | `0.6497` | `100.0%` | `87.0%` | `9` | `4` | `24` | `16` | `216.5` |
| `2024` | **Random Search** (`@9`) | `arch_863c380acd` | `#9` (`9` uniq, `0` hits) | **`0.6550`** | `100.0%` | `52.0%` | `10` | `3` | `31` | `24` | `229.9` |
| `2025` | **Evolutionary** (`@9` / `3gen`) | `arch_78be90bdc9` | `Gen 1` (`10` uniq, `8` hits) | `0.6610` | `100.0%` | `97.0%` | `8` | `3` | `23` | `16` | `186.1` / `206.0` |
| `2025` | **Random Search** (`@9`) | `arch_7055e3ef89` | `#9` (`9` uniq, `0` hits) | **`0.6649`** | `96.7%` | `55.0%` | `5` | `0` | `20` | `16` | `209.8` |
| `2026` | **Evolutionary** (`@9` / `3gen`) | `arch_e3e8eda56a` | `Gen 1` (`10` uniq, `8` hits) | `0.6457` | `93.3%` | `66.0%` | `7` | `0` | `28` | `24` | `232.2` / `261.0` |
| `2026` | **Random Search** (`@9`) | `arch_6327d7bcb8` | `#9` (`9` uniq, `0` hits) | **`0.6495`** | `95.0%` | `95.0%` | `5` | `0` | `20` | `16` | `185.1` |

*(Failed candidate count across all 5 EA + 5 RS runs: `0` failed evaluations.)*

---

## 3. Aggregate 5-Seed Summary

| Metric (`n = 5` seeds) | Random Search (`budget = 9`) | Evolutionary Search (`@9` unique) | Evolutionary Search (`full 3 gens`) |
|---|---:|---:|---:|
| **Best Validation Fitness $F(A)$** | **`0.6529 ± 0.0107`** | `0.6366 ± 0.0220` | `0.6366 ± 0.0220` |
| **Fitness Range `[Min, Max]`** | `[0.6367, 0.6649]` | `[0.6115, 0.6610]` | `[0.6115, 0.6610]` |
| **Validation Accuracy** | **`97.0% ± 3.0%`** | `95.3% ± 4.5%` | `95.3% ± 4.5%` |
| **Predefined Test Acc (`maxiter=25`)** | `77.8% ± 22.2%` | **`79.2% ± 16.4%`** | **`79.2% ± 16.4%`** |
| **Selected CX Gates** | **`0.8 ± 1.3`** | `1.6 ± 1.8` | `1.6 ± 1.8` |
| **Selected Depth** | **`8.2 ± 2.9`** | `10.0 ± 3.5` | `10.0 ± 3.5` |
| **Unique Evals Used** | `9.0 ± 0.0` | `9.0` (capped) | `9.0 ± 1.0` (`8–10`) |
| **Wall-Clock Runtime (s)** | **`220.8 ± 32.1 s`** | `244.0 ± 48.9 s` | `253.8 ± 42.9 s` |
| **Head-to-Head Wins (Validation $F$)** | **`5 / 5`** | `0 / 5` | `0 / 5` |
| **EA Improved After Gen 1?** | `—` | `1 / 5` (`Seed 123` only) | `1 / 5` (`Seed 123` only) |

---

## 4. Scientific Interpretation

1. **Random Search outperformed Evolutionary Search (`5–0–0` across seeds):** Under `pop_size=6`, `max_generations=3`, `elite_count=2`, `tournament_size=3`, Random Search achieved higher best validation fitness on every single tested seed (`mean 0.6529 ± 0.0107` vs. `0.6366 ± 0.0220`), lower average CX count (`0.8` vs. `1.6`), shallower depth (`8.2` vs. `10.0`), and lower wall-clock time (`220.8 s` vs. `253.8 s`).
2. **Premature diversity collapse in small-budget EA:** Because `tournament_size=3` selects strongly out of only `6` candidates and `elite_count=2` preserves the top third unchanged while `crossover_rate=0.7, mutation_rate=0.3` leaves copies unaltered, EA spent an average of `9.0` cache hits revisiting duplicates across 3 generations and improved beyond Generation 1 in only **`1 / 5` runs (`Seed 123`)**.
3. **Validation vs. Test Variance under `maxiter=25`:** Notice that both Random Search and Evolutionary Search selected several candidates with `95%–100%` validation accuracy on `60` validation samples whose short `maxiter=25` COBYLA fits generalized poorly on held-out test (`52%–66%`, e.g., `arch_863c380acd`, `arch_7055e3ef89`, `arch_a27bc05dd9`), inflating test variance (`77.8% ± 22.2%` RS vs. `79.2% ± 16.4%` EA).

**Defensible Research Claim:** Evolutionary search works correctly as an engineering optimizer and respects validation/noise constraints, **but under the 9-evaluation / 3-generation budget it does not demonstrate superiority over uniform random sampling**. Claims of algorithmic superiority of evolutionary operators over random search are unsupported and must not be made.
