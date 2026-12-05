# Initial Technical Audit — Team 21 QAS Project

**Branch:** `research-improvements-validation` (branched cleanly from `main` at commit `f085d23f89da5890b940a80780b733805ef57338`)  
**Audit Date:** 2026-12-05  
**Repository:** https://github.com/Utsav-CODE-BOT/Quantum-endsem

---

## 1. Current Repository State & Environment

- **Base Commit (`main`):** `f085d23` (`docs(presentables1): replace legacy presentables with verified final submission deliverables`)
- **Working Branch:** `research-improvements-validation` (created prior to any code edits)
- **Untracked Prior Isolated Folder:** `experiments/additional_experiments/` (preliminary exploratory validation scripts generated prior to this audit)
- **Measured Runtime Environment (`.venv`):**
  - Python: `3.11.9`
  - NumPy: `2.4.6`
  - SciPy: `1.15.3`
  - scikit-learn: `1.9.1`
  - Matplotlib: `3.11.2`
  - PyYAML: `6.0.3`
  - Qiskit: `1.4.2`
  - Qiskit Aer: `0.16.4`
  - Streamlit: `1.47.1`
  - Pytest: `9.2.0`

---

## 2. Code Architecture Summary

- **Data & Preprocessing (`src/data/`, `src/preprocessing/`):** Loads binary Fashion-MNIST classes `0` (T-shirt/top) and `9` (Ankle boot) into a fixed stratified `200 / 60 / 100` (train/val/test) split stored in `data/processed/fashion_mnist_quantum_ready.npz`. Fits PCA (`n_components=4`, `66.14%` cumulative explained variance) and min–max scaling (`[0, π]`) strictly on training samples.
- **Quantum Models (`src/quantum/`):** Builds 4-qubit `RY` angle-encoded `ConfigurableVQC` circuits (`AnsatzBuilder`, `VQCCircuitGenerator`, `SamplerQNN` parity readout, COBYLA optimizer).
- **Fitness & Evaluation (`src/evaluation/`):** `FitnessCalculator` implements:
  - $F(A) = 0.50\,P(A) - 0.30\,C(A) + 0.20\,R(A)$
  - $C(A) = \frac{1}{2}\left[\min(1, \text{depth}/50) + \min(1, N_{2Q}/30)\right]$
  - $R(A) = \text{clipped}(\text{Acc}_{\text{noisy}}/\text{Acc}_{\text{val}} \in [0, 1])$, returning `0.0` if `Acc_val <= 0`, missing, or non-finite.
  - `ArchitectureEvaluator` caches by SHA-256 signature of architecture + data split fingerprints + optimizer + noise + weights, evaluating validation accuracy and Qiskit Aer `Medium_Noise` (`0.001 / 0.01 / 0.015`, `1,024` shots) without exposing held-out test data.
- **Search Engine (`src/optimization/`):** `ArchitectureSpace`, `ArchitectureGenerator`, `TournamentSelection`, `ArchitectureCrossover`, `ArchitectureMutation`, `EvolutionarySearchEngine`. Currently lacks any controlled random-search module.
- **Baselines (`src/baselines/`):** `ClassicalSVM` (`linear`, `rbf`), `ClassicalMLP` (`hidden_layer_sizes=(4,)`, `max_iter=300`, `adam`), and fixed VQCs (`shallow`, `standard`, `deep`).
- **Dashboard & Persistence (`ui/`, `scripts/`):** Multi-page Streamlit dashboard (`ui/app.py`, `ui/pages/1..8_*.py`, `ui/services/`) reading saved JSON/pickle artifacts and supporting live search runs.

---

## 3. Confirmed Implementation Defects

1. **`ArchitectureSpace.validate()` boolean bug on `entanglement_freq` (`src/optimization/architecture_space.py:76`):**
   - Current code:
     ```python
     if config.entanglement_freq not in self.entanglement_freq_options and config.entanglement_freq <= 0:
         raise ArchitectureValidationError(...)
     ```
   - Because `and` is used instead of strict membership checking (`not in self.entanglement_freq_options`), any positive unsupported frequency such as `entanglement_freq = 3` or `99` silently passes validation even though `entanglement_freq_options = (1, 2)`.
   - Related hardcoded checks in `ArchitectureSpace.validate()`:
     - `rotation_gates` checks element-wise membership in `("rx", "ry", "rz")` rather than validating combinations or honoring custom `self.rotation_gate_options` when enforced, and does not normalize case consistently across checks (`config.entanglement_freq` checks exact int without `bool` guard).
     - `feature_rotation` checks hardcoded `("rx", "ry", "rz")` instead of `self.feature_rotation_options` (default `("ry",)`).
     - `measurement_strategy` checks hardcoded `("parity", "single_qubit")` instead of `self.measurement_strategies` (default `("parity",)`).
2. **`tests/conftest.py:97` unconditional write to tracked `experiments/results/test_report.json`:**
   - Every `pytest` execution overwrites `experiments/results/test_report.json` (`1061f67`), colliding with preservation of historical baseline artifacts unless parameterized via an environment override or separate report output path.
3. **Stale Numerical & Algorithmic Documentation (`docs/`):**
   - `docs/limitations.md:50` still claims the framework *"cut quantum depth by 58.3% and parameter count by 33.3% without sacrificing classification accuracy"* (reflecting an obsolete pre-standardization circuit; actual `EXP-BENCH-20261120` vs. Fixed Standard VQC is `-16.67%` depth `12→10`, `+33.33%` parameter **increase** `24→32`, `+8.82%` total gate **increase** `34→37`, and `-5 pp` test accuracy `95%→90%`).
   - `docs/methodology.md:74–81` lists incorrect hyperparameters (`tournament k=2`, `L in [1,6]`, `entanglement_freq in [1,3]`, `n_elite=1`) whereas actual implementation & `configs/evolutionary_search.yaml` / `EXP-SEARCH-4169EE9360` use `tournament_size=3`, `L in [1,5]`, `entanglement_freq in (1,2)`, `elite_count=2`.

---

## 4. Suspected Issues & Experimental Weaknesses (Requiring Controlled Testing)

1. **Unexplained Classical MLP Baseline Failure (`40%` test, `30%` validation):**
   - `ClassicalMLP` uses `hidden_layer_sizes=(4,)` (`25` parameters), `ReLU`, `Adam (lr=0.001)`, `max_iter=300`, `random_seed=42` directly on quantum min–max `[0, π]` inputs. On a 50/50 balanced test set (`100` samples), `40%` is worse than single-class majority guessing. Controlled diagnostics across iteration budgets, optimizers (`Adam` vs. `LBFGS`), layer widths (`(4,)`, `(16,)`, `(32,)`, `(16, 8)`), scaling, and seeds are required to determine whether the cause is undertraining, configuration/scaling mismatch, or initialization collapse.
2. **Absence of a Random-Search Baseline (`EXP-SEARCH-4169EE9360` evaluated 9 unique candidates, winner in Generation 1):**
   - `search_history.json` shows `arch_4169ee9360` appeared in Generation 1 and was never beaten across Generations 2–3 (`9` unique evals, `9` cache hits). Without a matched-budget multi-seed Random Search baseline using the exact same `ArchitectureSpace`, `ArchitectureEvaluator`, `COBYLA maxiter=25`, and `Medium_Noise`, evolutionary operators (`tournament`, `crossover`, `mutation`) cannot be verified as beneficial over random sampling.
3. **Pareto Framing vs. True Non-Dominated Filtering (`ui/components/charts.py`, `src/visualization/search_plots.py`, `README.md`):**
   - Plots and UI callouts label `Accuracy vs Circuit Depth` as a "Pareto Frontier". Under `EXP-BENCH-20261120`, Fixed Shallow VQC (`99%`, `depth=6`, `3 CX`) dominates `arch_4169ee9360` (`90%`, `depth=10`, `1 CX`) on both accuracy and depth, while `arch_4169ee9360` is non-dominated only when `CX count` (`1 < 3`) is an axis.

---

## 5. Existing Test Coverage

- `16` files under `tests/` (`conftest.py` + `15` test modules), archived `experiments/results/test_report.json` (`1061f67`): `148` passed, `0` failed, `0` skipped.
- **Coverage gaps identified:** No test verifies rejection of `entanglement_freq = 3` or `0` or `-1` in `ArchitectureSpace.validate()`; no tests exist for `RandomSearchEngine`; no controlled multi-config diagnostic tests exist for MLP convergence/label mapping.

---

## 6. Reproducibility Limitations

- Saved `EXP-SEARCH-4169EE9360` used `COBYLA maxiter=25` whereas `EXP-BENCH-20261120` used `maxiter=35`; cross-run seed sensitivity (`5+` seeds) has not been saved in official results.
- Simulation noise uses synthetic Qiskit Aer depolarizing/readout channels (`1,024` shots) rather than hardware calibration or coupling-map transpilation.

---

## 7. Planned Code & Validation Modifications

1. **Phase 2:** Fix `ArchitectureSpace.validate()` in `src/optimization/architecture_space.py` to strictly enforce `entanglement_freq_options`, `feature_rotation_options`, `measurement_strategies`, and `rotation_gates` / `layer` / `qubit` bounds; add optional `QAS_TEST_REPORT_PATH` support in `tests/conftest.py` so running pytest preserves historical `experiments/results/test_report.json`; add regression tests in `tests/test_architecture_generator.py`.
2. **Phase 3:** Run controlled MLP baseline diagnostics reproducing `40%` plus testing `(4,)`, `(16,)`, `(32,)`, `(16, 8)` with `Adam` and `(16,)` with `LBFGS` (plus multi-seed & convergence controls) -> save to `experiments/results/improvements/mlp_diagnostics.json`, figures, and `MLP_BASELINE_DIAGNOSTIC.md`.
3. **Phase 4:** Implement `src/optimization/random_search.py` reusing `ArchitectureSpace`, `ArchitectureGenerator`, `ArchitectureEvaluator`, `FitnessCalculator`, `SeedManager`; run paired `5`-seed (`[42, 123, 2024, 2025, 2026]`, `budget=9` unique, `maxiter=25`) comparison vs. `EvolutionarySearchEngine` -> save JSONs, plots, and `EVOLUTIONARY_VS_RANDOM_SEARCH.md`.
4. **Phase 5:** Perform formal dominance/tradeoff audit across Fixed Shallow/Standard/Deep/Selected VQCs -> save plots and `RESOURCE_ACCURACY_ANALYSIS.md`.
5. **Phase 6:** Fix stale documentation claims (`docs/limitations.md`, `docs/methodology.md`, `scripts/run_benchmarks.py` docstring, UI/chart wording) and record exact discrepancy map without breaking `presentables1/`.
6. **Phase 7:** Execute targeted scientific extensions (fitness weight sensitivity, COBYLA iteration budget sensitivity `25/35/75`, fitness ablation, hardware-aware coupling-map transpilation, and a second harder binary Fashion-MNIST pair).
7. **Phase 8–10:** Add full regression tests, run complete `pytest` suite cleanly, launch/verify Streamlit app services, and write `EXPERIMENT_REPRODUCIBILITY.md` + `FINAL_IMPROVEMENT_AUDIT.md`.

---

## 8. Preserved Historical Artifacts (SHA-256 Baseline Checksums)

All files below MUST remain completely unchanged (`SHA-256` verified at Phase 1 start):

- `experiments/results/baseline_vqc_results.json`: `F4360CE846C11087E4A57176AA7E6F34E39EAB5B6B1C4C12A409BB8A0097FE99`
- `experiments/results/benchmark_comparison.json`: `FEF1EECE458808EAAD68DDBC3F02E7EE9E40D6B3958EA62CDDF557E99814DCDE`
- `experiments/results/best_architecture.json`: `62D8E65D8ED0F0F93E3679A334A6DE43E84E70E21EC74A4F3EE6A5C8B28C4C49`
- `experiments/results/noise_experiment_results.json`: `56281C4E4B74C0F59A3336DC2BFC7D6CE9F1CA9C4825B1FDC55B1E69EB00F90A`
- `experiments/results/search_history.json`: `21453FB28CFBD58D004E3F279CB3691A25C5AE6B111E4AFC53A7266F90998961`
- `experiments/results/test_report.json`: `A9407D9F437B38FA9AA931A308ACD7C4E652E017DDCA263286F9B3C8C6DB2E07`
- `experiments/checkpoints/baseline_vqc.pkl`: `85AA1B5E58CCF4A87F4C7D1B657750E6617E007D1CA33B2C9B46D48FB9A67A29`
- `experiments/checkpoints/optimized_vqc.pkl`: `AA7C977C66EB0317C168F5514ED0DA29357BCD55A33F55D`
