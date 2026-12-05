# Phase 5 Report — Resource–Accuracy Dominance & Tradeoff Analysis

**Analysis Script:** `scripts/run_resource_accuracy_analysis.py`  
**Output Data:** `experiments/results/improvements/resource_accuracy_analysis.json`  
**Figures:**
- `experiments/figures/improvements/resource_accuracy_standardized.png`
- `experiments/figures/improvements/resource_accuracy_validation_candidates.png`

---

## 1. Standardized Benchmark Comparison (`EXP-BENCH-20261120`, `maxiter = 35`)

Verified directly against preserved `experiments/results/benchmark_comparison.json` and `src/evaluation/fitness.py`:

| Model | Val Acc | Test Acc | Depth | CX Gates | Params | Total Gates | $C(A)$ | ND (`Test vs CX`) | ND (`Test vs Depth`) | ND (`Test vs C(A)`) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **Fixed Shallow VQC** | `100.00%` | **`99.00%`** | **`6`** | `3` | **`8`** | **`15`** | **`0.1100`** | **Yes** | **Yes** | **Yes** |
| **Fixed Standard VQC** | `98.33%` | `95.00%` | `12` | `6` | `24` | `34` | `0.2200` | No | No | No |
| **Fixed Deep VQC** | `93.33%` | `92.00%` | `27` | `16` | `40` | `60` | `0.5367` | No | No | No |
| **Search-Selected (`arch_4169ee9360`)** | `88.33%` | `90.00%` | `10` | **`1`** | `32` | `37` | `0.1167` | **Yes** | No | No |

### Normalized Complexity Calculations ($C(A) = \frac{1}{2}[\min(1, d/50) + \min(1, N_{2Q}/30)]$)
- **Fixed Shallow VQC:** $\frac{1}{2}(6/50 + 3/30) = \frac{1}{2}(0.1200 + 0.1000) = \mathbf{0.1100}$
- **Search-Selected (`arch_4169ee9360`):** $\frac{1}{2}(10/50 + 1/30) = \frac{1}{2}(0.2000 + 0.0333) = \mathbf{0.1167}$
- **Fixed Standard VQC:** $\frac{1}{2}(12/50 + 6/30) = \frac{1}{2}(0.2400 + 0.2000) = \mathbf{0.2200}$
- **Fixed Deep VQC:** $\frac{1}{2}(27/50 + 16/30) = \frac{1}{2}(0.5400 + 0.5333) = \mathbf{0.5367}$

---

## 2. Formal Non-Dominance Audit

Among the four standardized models evaluated in `EXP-BENCH-20261120`:

1. **Accuracy vs. CX Count:** Both **`Fixed Shallow VQC`** (`99%`, `3` CX) and **`Search-Selected VQC`** (`90%`, `1` CX) are **observed non-dominated configurations**—no evaluated baseline achieves higher accuracy with `<= 1` CX, and no evaluated baseline uses fewer CX gates than `1`. Standard VQC (`95%`, `6` CX) and Deep VQC (`92%`, `16` CX) are strictly dominated by Fixed Shallow VQC.
2. **Accuracy vs. Circuit Depth:** **`Fixed Shallow VQC`** (`99%`, `depth = 6`) **strictly dominates** all three other circuits, including Search-Selected (`90%`, `depth = 10`).
3. **Accuracy vs. Normalized Complexity $C(A)$:** **`Fixed Shallow VQC`** (`99%`, `C = 0.1100`) **strictly dominates** all three other circuits, including Search-Selected (`90%`, `C = 0.1167`).
4. **3-Objective `(Accuracy ↑, CX ↓, Depth ↓)`:** Only `Fixed Shallow VQC` (`99%`, `3` CX, `d=6`) and `Search-Selected VQC` (`90%`, `1` CX, `d=10`) are non-dominated among these four models.

---

## 3. Multi-Seed Search Candidate Pool (Validation Objective Only)

Evaluating all **`81`** unique architectures observed across the Phase 4 multi-seed pool (`COBYLA maxiter=25`, `60` validation samples; strictly without test-set leakage):
- **Validation Acc vs. CX Count non-dominated configurations (`2` of `81`):**
  - `arch_a1d9c24c2f` (`0` CX, `98.33%` val accuracy)
  - `arch_21db4e0554` (`1` CX, `100.00%` val accuracy)
- **Validation Acc vs. Normalized Complexity $C(A)$ non-dominated configurations (`4` of `81`):**
  - `arch_68e36ef298` (`C = 0.0300`, `65.00%` val)
  - `arch_7055e3ef89` (`C = 0.0500`, `96.67%` val)
  - `arch_a1d9c24c2f` (`C = 0.0700`, `98.33%` val)
  - `arch_21db4e0554` (`C = 0.1267`, `100.00%` val)
- Notice `arch_4169ee9360` (`maxiter=25`: `90.00%` val, `1` CX, `C=0.1167`) lies strictly **below** the observed validation tradeoff curve across the wider `81`-candidate multi-seed pool (dominated by `arch_21db4e0554` on `val_acc vs CX` and `arch_a1d9c24c2f` on both `val_acc vs CX` and `val_acc vs C`).

---

## 4. Scientific Limitations & Accurate Framing

- `arch_4169ee9360` is **not globally Pareto-optimal** and should never be described as minimizing all circuit resources or achieving the highest accuracy.
- Its exact defensible distinction relative to Fixed Standard VQC (`EXP-BENCH-20261120`) is: `-83.33%` CX gates (`6 → 1`), `-16.67%` depth (`12 → 10`), `+33.33%` trainable parameters (`24 → 32`), `+8.82%` total logical gates (`34 → 37`), and `-5.00 pp` held-out test accuracy (`95% → 90%`).
- Meanwhile, `Fixed Shallow VQC` (`99%` test, `depth=6`, `3` CX, `15` gates, `8` params, `C=0.1100`) is both **more accurate** and **shallower** than `arch_4169ee9360` under the standardized protocol.
