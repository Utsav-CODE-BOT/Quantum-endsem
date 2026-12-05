# Final Research & Implementation Improvement Audit — Team 21 QCA Project

**Branch:** `research-improvements-validation` (branched from `main` at `f085d23`)  
**Repository:** `https://github.com/Utsav-CODE-BOT/Quantum-endsem`  
**Course:** `23AID303 — Quantum Computing and Algorithms` (Amrita Vishwa Vidyapeetham, Bengaluru)  
**Date:** `2026-12-05`

---

## 1. Executive Summary

Every core phase of the improvement plan has been implemented, experimentally validated, and regression-tested cleanly on branch `research-improvements-validation`, while keeping all preserved historical artifacts (`EXP-BENCH-20261120`, `EXP-SEARCH-4169EE9360`, checkpoints `baseline_vqc.pkl`/`optimized_vqc.pkl`, `experiments/results/test_report.json`, and `presentables1/`) **bit-for-bit intact**:

1. **Architecture Validation Bug Fixed (`src/optimization/architecture_space.py`):** Replaced `not in ... and <= 0` with strict membership (`not in`), added `bool`/`None` guards, and enforced `rotation_gate_options`, `feature_rotation_options`, and `measurement_strategies` against `ArchitectureSpace` options (`21` new regression tests in `tests/test_architecture_generator.py`).
2. **40% Classical MLP Root Cause Proven (`scripts/run_mlp_diagnostics.py`):** Reproduced exact `seed=42` failure (`30.0%` val / `40.0%` test, `25` params) across 11 configurations × 5 seeds (`[42, 123, 2024, 2025, 2026]`). Root cause is **joint undertraining (`0/5` converged at `max_iter=300`, `2/4` dead ReLUs stalling near `loss=0.6977`) and uncentered `[0, π]` inputs**, NOT model incapacity: keeping exact `25` parameters with `StandardScaler` (`100.0% ± 0.0%` val/test) or `tanh` (`99.7% ± 0.8%` val) solves it completely, as do Tuned MLPs (`(16,)`, `(32,)`, `(16, 8)`: `100.0% ± 0.0%` val, `99.6%–100.0%` test).
3. **Fair Random Search vs. Evolutionary Search (`src/optimization/random_search.py`, `scripts/run_search_comparison.py`):** Under matched `9` unique evaluations (`maxiter=25`, `5` seeds, cache-isolated), **Random Search outperformed Evolutionary Search on 5/5 seeds (`5–0–0`)** on validation fitness (`0.6529 ± 0.0107` vs. `0.6366 ± 0.0220`), average CX (`0.8` vs. `1.6`), depth (`8.2` vs. `10.0`), and wall time (`220.8s` vs. `253.8s`); EA improved past Generation 1 in only `1/5` runs (`Seed 123`).
4. **Resource–Accuracy Dominance Audit (`scripts/run_resource_accuracy_analysis.py`):** Verified formally against `EXP-BENCH-20261120` that `arch_4169ee9360` (`90%` test, `1` CX, `depth 10`, `C=0.1167`) is non-dominated vs. `Fixed Shallow VQC` (`99%` test, `3` CX, `depth 6`, `C=0.1100`) **only on CX count (`1` CX)**, while `Fixed Shallow VQC` strictly dominates on accuracy, depth, parameter count (`8` vs. `32`), total gates (`15` vs. `37`), and scalar complexity `C(A)`.
5. **Scientific Extensions A–E (`scripts/run_scientific_extensions.py`):**
   - **A (Weights):** Winner shifts (`arch_7055e3ef89` `0` CX under balanced/complexity weights vs. `arch_78be90bdc9` `3` CX, `100%` val under accuracy/noise weights).
   - **B (COBYLA Budget `25/35/75`):** `Fixed Deep VQC` climbs `92% -> 100%` test accuracy (`arch_4169ee9360`: `90% -> 93%`), establishing COBYLA under-budgeting at `35` iterations.
   - **C (Ablations):** Removing complexity/noise penalties causes `Perf_only` to select `8–15` CX circuits; adding `−0.30 × C(A)` reduces CX to `0–1`.
   - **D (Hardware Transpilation):** `arch_4169ee9360` retains `1` CX across `Linear_4Q` and `T_HeavyHex_4Q` (`opt_level=3`), whereas `Fixed Deep VQC` inflates `16 -> 58` CX (`Linear`) and `16 -> 37` CX (`Heavy-Hex`); however, `arch_4169ee9360` expands to `38` native depth (`87 rz + 58 sx`) vs. Shallow (`13–20`) and Standard (`22–31`).
   - **E (Harder Pair `Class 0 vs Class 6`):** Separability drops across all models (`RBF SVM 81%`, `Linear SVM 80%`, `Tuned MLP 77%`, `Shallow/Std VQC 73–74%`, `EA 69%`, `RS 68%` test), confirming `0 vs 9`'s `99–100%` ceiling is dataset-pair-specific.
6. **UI & Docs Reconciliation (`NUMERICAL_DISCREPANCY_REPORT.md` + Streamlit Fixes):** Corrected `docs/limitations.md`, `docs/methodology.md`, `ui/pages/1_Overview.py` double-minus delta polarity, `ui/components/charts.py` chart title, AND resolved two pre-existing Streamlit runtime crashes caught during `AppTest` verification: `ui/components/metric_cards.py` (`icon` param mismatch with `ui/app.py`) and `ui/pages/2_Dataset_Explorer.py` (`create_class_distribution_chart` → `create_class_distribution_bar`). All **9/9 Streamlit pages** now load cleanly and **178/178 unit/integration tests pass**.

---

## 2. Modified & Created Files Inventory

### Existing Files Modified (`13` files, `+134 / -37` lines)
- `src/optimization/architecture_space.py` — fixed `entanglement_freq` `and -> not in` bug, `bool`/`None` guards, strict gate/rotation/measurement validation
- `src/optimization/__init__.py` — exported `RandomSearchEngine`, `RandomSearchResult`
- `docs/limitations.md` — reconciled `-16.67%` depth / `+33.33%` params / `-83.33%` CX vs. Standard VQC and noted Shallow VQC (`99%`)
- `docs/methodology.md` — corrected GA config (`pop=6, gens=3, elite=2, tournament=3, layers=[1,5], freq=(1,2)`)
- `scripts/run_benchmarks.py` — replaced `"Pareto candidate"` docstring wording with scalarized objective wording
- `ui/app.py` & `ui/components/metric_cards.py` — added optional `icon` support and fixed depth delta sign formatting
- `ui/pages/1_Overview.py` — fixed `--33.3%` double-minus parameter delta & CX polarity
- `ui/pages/2_Dataset_Explorer.py` — fixed broken `create_class_distribution_chart` import/call to `create_class_distribution_bar`
- `ui/components/charts.py` — updated scatter plot title from `"Pareto Frontier..."` to `"Resource-Accuracy Trade-off..."`
- `tests/conftest.py` — added `QAS_TEST_REPORT_PATH` override so tests never overwrite `experiments/results/test_report.json`
- `tests/test_architecture_generator.py` — added `21` validation regression tests
- `tests/test_baselines.py` — added `test_classical_mlp_reproducibility_and_param_counts`

### New Code, Scripts, Data, Figures & Reports Created
- `src/optimization/random_search.py`, `tests/test_random_search.py`
- `scripts/`: `run_mlp_diagnostics.py`, `run_search_comparison.py`, `run_resource_accuracy_analysis.py`, `run_scientific_extensions.py`, `plot_scientific_extensions.py`
- `experiments/results/improvements/`: `mlp_diagnostics.json`, `random_search_results.json`, `evolutionary_search_multiseed.json`, `search_comparison_summary.json`, `resource_accuracy_analysis.json`, `scientific_extensions.json`, `test_report_phase2.json`, `test_report_random_unit.json`, `test_report_final.json`
- `experiments/figures/improvements/`: `mlp_training_curves.png`, `mlp_confusion_matrices.png`, `search_comparison.png`, `search_seed_variability.png`, `resource_accuracy_standardized.png`, `resource_accuracy_validation_candidates.png`, `scientific_extensions.png`
- `reports/improvements/`: `INITIAL_TECHNICAL_AUDIT.md`, `VALIDATION_BUG_FIX.md`, `MLP_BASELINE_DIAGNOSTIC.md`, `EVOLUTIONARY_VS_RANDOM_SEARCH.md`, `RESOURCE_ACCURACY_ANALYSIS.md`, `NUMERICAL_DISCREPANCY_REPORT.md`, `SCIENTIFIC_EXTENSIONS.md`, `EXPERIMENT_REPRODUCIBILITY.md`, `PRESENTABLES_UPDATE_CHECKLIST.md`, `FINAL_IMPROVEMENT_AUDIT.md`

---

## 3. Supported vs. Unsupported Claims Audit

### Strictly Supported Claims
- `EXP-BENCH-20261120` preserved metrics: Linear/RBF SVM (`100%` test), Shallow VQC (`99%`, `3` CX, `depth 6`, `8` params), Standard VQC (`95%`, `6` CX, `depth 12`, `24` params), Deep VQC (`92%`, `16` CX, `depth 27`, `40` params), Search-Selected `arch_4169ee9360` (`90%`, `1` CX, `depth 10`, `32` params, `37` gates).
- Against Fixed Standard VQC, `arch_4169ee9360` reduces CX gates by `-83.33%` (`6 -> 1`) and logical depth by `-16.67%` (`12 -> 10`) while increasing parameters (`+33.33%`), total logical gates (`+8.82%`), and losing `-5.00 pp` test accuracy.
- Across synthetic `Linear_4Q` and `T_HeavyHex_4Q` topologies (`opt_level=3`), `arch_4169ee9360` avoids SWAP insertion (`1` transpiled CX vs. `37–58` CX for Deep VQC).
- The `40%` MLP baseline fails from unconverged `max_iter=300` + dead ReLUs on `[0, π]` inputs; `25`-parameter classical MLPs reach `100%` with `StandardScaler` (`0-mean` inputs).

### Unsupported Claims (Must NOT Be Made)
- Do **not** claim Evolutionary Search outperforms Random Search (Random Search beat EA `5–0–0` under the 9-evaluation protocol).
- Do **not** claim classical MLPs are incapable of solving the 4-PCA Fashion-MNIST task.
- Do **not** claim `arch_4169ee9360` dominates all VQCs on all metrics (`Fixed Shallow VQC` strictly beats it on test accuracy, logical depth, total gates, parameter count, and scalar `C(A)`).
- Do **not** claim noise robustness or transpiled gate metrics come from real physical IBM QPU runs (all noise metrics use Qiskit Aer depolarizing/readout models and synthetic coupling maps).
- Do **not** claim barren plateaus caused Deep VQC's lower `maxiter=35` accuracy (Extension B shows increasing COBYLA to `maxiter=75` reaches `100%`, and gradient variances were not computed).

---

## 4. Verification Status & Preserved File Safety

- **Unit & Integration Tests (post-final-edit):** `178 passed, 0 failed, 0 skipped` in `24.43s` (`experiments/results/improvements/test_report_final.json`).
- **Streamlit UI Smoke Test (`AppTest` across all 9 pages):** `ui/app.py` + `1_Overview.py` through `8_Documentation.py` all executed cleanly (`9/9` pass; minor non-fatal PyArrow mixed-type warning on `6_Model_Benchmarking.py` Depth column `int` vs. `'—'`).
- **Preserved SHA-256 Checksums:** Verified unchanged across all 9 preserved result/report/checkpoint files vs. `INITIAL_TECHNICAL_AUDIT.md`.

---

## 5. Remaining Limitations & Recommended Next Steps

1. Search budgets in `configs/evolutionary_search.yaml` (`pop=6`, `gens=3`, `elite=2`) remain small for evolutionary exploitation; future runs beyond 9 evaluations should expand population diversity and generations alongside Random Search baselines.
2. No `presentables1/` documents were edited in this branch; apply approved updates selectively using `reports/improvements/PRESENTABLES_UPDATE_CHECKLIST.md` while keeping the `15`-slide, `<=25`-page report, and `5–7`-page IEEE paper budgets.
3. Merge or cherry-pick `research-improvements-validation` onto `main` / push to GitHub only after user review.
