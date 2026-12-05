# Experiment Reproducibility Guide

**Branch:** `research-improvements-validation` (branched from `main` at `f085d23`)  
**Virtual Environment:** `.\.venv\Scripts\python.exe`

---

## 1. Verified Runtime Environment

| Component | Version |
|---|---|
| Operating System | Windows |
| Python | `3.11.9` |
| Qiskit | `1.4.2` |
| Qiskit Aer | `0.16.4` |
| NumPy | `2.4.6` |
| SciPy | `1.15.3` |
| scikit-learn | `1.9.1` |
| Matplotlib | `3.11.2` |
| PyYAML | `6.0.3` |
| Streamlit | `1.47.1` |
| Pytest | `9.2.0` |

---

## 2. Preserved Historical Baseline Artifacts (Immutable Checksums)

Do not overwrite these files when running new experiments or tests:

| Artifact | SHA-256 |
|---|---|
| `experiments/results/baseline_vqc_results.json` | `F4360CE846C11087E4A57176AA7E6F34E39EAB5B6B1C4C12A409BB8A0097FE99` |
| `experiments/results/benchmark_comparison.json` | `FEF1EECE458808EAAD68DDBC3F02E7EE9E40D6B3958EA62CDDF557E99814DCDE` |
| `experiments/results/best_architecture.json` | `62D8E65D8ED0F0F93E3679A334A6DE43E84E70E21EC74A4F3EE6A5C8B28C4C49` |
| `experiments/results/noise_experiment_results.json` | `56281C4E4B74C0F59A3336DC2BFC7D6CE9F1CA9C4825B1FDC55B1E69EB00F90A` |
| `experiments/results/search_history.json` | `21453FB28CFBD58D004E3F279CB3691A25C5AE6B111E4AFC53A7266F90998961` |
| `experiments/results/test_report.json` | `A9407D9F437B38FA9AA931A308ACD7C4E652E017DDCA263286F9B3C8C6DB2E07` |
| `experiments/results/RESEARCH_REPORT.md` | `40E5C95B142A561E007D7F98F9B3827CE8B565281F3447847812EAE7F661C750` |
| `experiments/checkpoints/baseline_vqc.pkl` | `85AA1B5E58CCF4A87F4C7D1B657750E6617E007D1CA33B2C9B46D48FB9A67A29` |
| `experiments/checkpoints/optimized_vqc.pkl` | `AA7C977C66EB0317C168F26F30F5BED865D05F5514ED0DA29357BCD55A33F55D` |

Always set `QAS_TEST_REPORT_PATH` when running `pytest` so `tests/conftest.py` writes the session summary outside `experiments/results/test_report.json`.

---

## 3. Exact Commands to Reproduce All New Experiments

```powershell
# 1. Verify original project reproducibility check
.\.venv\Scripts\python.exe scripts\verify_reproducibility.py

# 2. Phase 3: Controlled Classical MLP Diagnostic (11 configs x 5 seeds: 42, 123, 2024, 2025, 2026)
.\.venv\Scripts\python.exe scripts\run_mlp_diagnostics.py
# -> experiments/results/improvements/mlp_diagnostics.json
# -> experiments/figures/improvements/mlp_training_curves.png
# -> experiments/figures/improvements/mlp_confusion_matrices.png

# 3. Phase 4: Paired Evolutionary Search vs Random Search (5 seeds, budget=9, maxiter=25)
.\.venv\Scripts\python.exe scripts\run_search_comparison.py --seeds 42 123 2024 2025 2026 --budget 9 --maxiter 25
# -> experiments/results/improvements/random_search_results.json
# -> experiments/results/improvements/evolutionary_search_multiseed.json
# -> experiments/results/improvements/search_comparison_summary.json
# -> experiments/figures/improvements/search_comparison.png
# -> experiments/figures/improvements/search_seed_variability.png

# 4. Phase 5: Resource-Accuracy Dominance Analysis (reads Phase 4 JSONs + standardized benchmark)
.\.venv\Scripts\python.exe scripts\run_resource_accuracy_analysis.py
# -> experiments/results/improvements/resource_accuracy_analysis.json
# -> experiments/figures/improvements/resource_accuracy_standardized.png
# -> experiments/figures/improvements/resource_accuracy_validation_candidates.png

# 5. Phase 7: Scientific Extensions A-E + Plot Generation
.\.venv\Scripts\python.exe scripts\run_scientific_extensions.py
.\.venv\Scripts\python.exe scripts\plot_scientific_extensions.py
# -> experiments/results/improvements/scientific_extensions.json
# -> experiments/figures/improvements/scientific_extensions.png

# 6. Phase 8: Full Regression Suite (preserving historical test_report.json)
$env:QAS_TEST_REPORT_PATH = "experiments/results/improvements/test_report_final.json"
.\.venv\Scripts\pytest.exe tests\ -v

# 7. Launch Interactive Research Dashboard
.\.venv\Scripts\streamlit.exe run ui/app.py
```

---

## 4. Seed Policy

- All multi-seed diagnostics and search benchmarks use fixed integer seeds `[42, 123, 2024, 2025, 2026]`.
- Search runs derive component sub-seeds via `SeedManager(seed).derive_seed("arch_generator")`, `SeedManager(seed).derive_seed("evolutionary_search")` / `"random_search"`, and `SeedManager(seed).derive_seed("vqc_evaluator")`.
- Data splits and PCA/angle transformations in `data/processed/fashion_mnist_quantum_ready.npz` fit strictly on the 200-sample training partition; Extension E (`Class 0 vs Class 6`) constructs a fresh leakage-free 200/60/100 split using `DatasetSplitter` and `PreprocessingPipeline`.
