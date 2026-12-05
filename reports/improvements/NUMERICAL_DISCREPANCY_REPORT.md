# Phase 6 — Numerical & Algorithmic Claim Discrepancy Report

Audit of repository documentation, UI labels, scripts, and submission deliverables against `EXP-BENCH-20261120` (`experiments/results/benchmark_comparison.json`), `EXP-SEARCH-4169EE9360` (`experiments/results/search_history.json`), `configs/evolutionary_search.yaml`, and `src/evaluation/fitness.py`.

---

## 1. Ground-Truth Standardized Reference (`EXP-BENCH-20261120`)

Comparing **Search-Selected VQC (`arch_4169ee9360`)** vs. **Fixed Standard Baseline VQC**:
- **Depth:** `12 → 10` = **-16.67%** reduction
- **CX gates:** `6 → 1` = **-83.33%** reduction
- **Trainable parameters:** `24 → 32` = **+33.33% increase** (not a reduction)
- **Total logical gates:** `34 → 37` = **+8.82% increase** (not a reduction)
- **Test accuracy:** `95.00% → 90.00%` = **-5.00 percentage points**
- **Comparison against Fixed Shallow VQC:** Shallow VQC (`depth 6`, `3` CX, `15` total gates, `8` params) achieves **`99.00%` test accuracy**, dominating `arch_4169ee9360` on accuracy, depth, total gates, and normalized complexity `C(A)` (`0.1100` vs. `0.1167`).

---

## 2. Discrepancies Found & Reconciliations Applied

| Location | Stale / Inaccurate Claim Found | Verified Truth | Action Taken |
|---|---|---|---|
| `docs/limitations.md:50` | Claimed *"cut quantum depth by 58.3% and parameter count by 33.3% without sacrificing classification accuracy"* | Depth `-16.67%` (`12→10`), params `+33.33%` (`24→32`), total gates `+8.82%` (`34→37`), accuracy `-5 pp` (`95%→90%`), Shallow VQC `99%` (`depth=6`) | Corrected in `docs/limitations.md` |
| `docs/methodology.md:74–81` | Listed `tournament k=2`, `L in [1,6]`, `entanglement_freq in [1,3]`, `n_elite=1` | Actual `configs/evolutionary_search.yaml` & `ArchitectureSpace`: `tournament_size=3`, `L in [1,5]`, `entanglement_freq in (1,2)`, `elite_count=2` | Corrected in `docs/methodology.md` |
| `ui/pages/1_Overview.py:268–290` | Used `base - best` yielding double-minus `--33.3%` for parameters and `+5 CX gates` for a `-5 CX` reduction | Parameter delta is `+33.3%` (`negative`), CX delta is `-5 CX gates` (`positive`) | Fixed sign & color polarity in `ui/pages/1_Overview.py` |
| `ui/components/charts.py:142` | Titled validation accuracy vs. depth scatter `"Pareto Frontier: Accuracy vs Circuit Depth"` | Search uses weighted scalarization; Fixed Shallow VQC dominates `arch_4169ee9360` on `(Acc, Depth)` | Renamed to `"Resource-Accuracy Trade-off: Validation Accuracy vs Circuit Depth"` |
| `scripts/run_benchmarks.py:10` | Commented `"compact Pareto candidate"` | Candidate comes from weighted scalarization | Updated docstring to `"scalarized accuracy-resource-noise candidate"` |
| `docs/DEVELOPMENT_PROGRESS.md:16,58` | Archived Phase-level log still records an early superseded architecture (`arch_6327d7bcb8`, `-58.3%` depth) | Historical early dev log from Oct/Nov prior to standardization | Preserved as historical dev log with note; active submission uses `arch_4169ee9360` |
| `presentables1/` (slides, report, IEEE paper) | Audited cleanly prior to this pass | Already matches `EXP-BENCH-20261120` & `EXP-SEARCH-4169EE9360` (`83.33%` CX cut, `37 vs 34` gates, `0.1100 vs 0.1167`, `-5 pp`) | Preserved untouched during experimental validation; document update list prepared separately in Phase 10 |
