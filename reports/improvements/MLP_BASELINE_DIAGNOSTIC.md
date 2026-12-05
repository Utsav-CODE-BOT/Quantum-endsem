# Phase 3 Report — Classical MLP Baseline Diagnostic

**Script:** `scripts/run_mlp_diagnostics.py`  
**Results JSON:** `experiments/results/improvements/mlp_diagnostics.json`  
**Figures:** `experiments/figures/improvements/mlp_training_curves.png`, `experiments/figures/improvements/mlp_confusion_matrices.png`

---

## 1. Original Baseline Reproduction (`seed=42`, `hidden=(4,)`, `max_iter=300`)

Reproduced `ClassicalMLP(hidden_layer_sizes=(4,), activation="relu", alpha=0.001, max_iter=300, random_seed=42)` on `data/processed/fashion_mnist_quantum_ready.npz` without modifying `src/baselines/classical_nn.py`:

- **Dataset Audit:**
  - Shapes: `train=(200, 4)`, `val=(60, 4)`, `test=(100, 4)`
  - Class balance: `[100, 100]` train, `[30, 30]` val, `[50, 50]` test
  - Feature ranges (`[0, π]` angle-scaled): `min=[0, 0, 0, 0]`, `max=[3.1416, 3.1416, 3.1416, 3.1416]`, `mean=[1.7366, 1.5544, 1.6783, 1.2692]`
- **Exact Reproduced Outcome (`seed=42`):**
  - `num_parameters`: `25`
  - `n_iter`: `300`, `converged = False` (`ConvergenceWarning` emitted at `300`)
  - Loss: `1.090404` → `0.697708` (stalled near binary coin-flip cross-entropy $\ln 2 \approx 0.6931$)
  - Training accuracy: `51.5%`
  - Validation accuracy: **`30.0%`** (`val_F1 = 0.2929`, confusion matrix `[[12, 18], [24, 6]]`)
  - Test accuracy: **`40.0%`** (`precision = 0.3974`, `recall = 0.4000`, `F1 = 0.3961`, `ROC AUC = 0.4020`, confusion matrix `[[24, 26], [34, 16]]`, predicted class counts `[58, 42]`)
  - **Dead ReLU check:** `2` of `4` hidden ReLU units produced zero activation across all `200` training samples. The classifier did **not** collapse into predicting a single majority class (`58` vs. `42`); rather, it failed to leave the initial $\approx \ln 2$ loss basin before `max_iter=300`.

---

## 2. Controlled Multi-Seed Diagnostic Table (`seeds = [42, 123, 2024, 2025, 2026]`)

All configuration choices follow validation selection discipline (`StandardScaler` / training strictly on `X_train`; validation used for comparison; test results reported solely for predefined diagnostics and never used for tuning). Larger/re-configured MLPs are explicitly labeled **Tuned Classical MLP** rather than capacity-matched 25-parameter baselines.

| Configuration | Role / Classification | Params | Seed-42 Conv (iter) | Seed-42 Val / Test | 5-Seed Conv | 5-Seed Val Acc (mean ± sd) | 5-Seed Test Acc (mean ± sd) |
|---|---|---:|:---:|---:|:---:|---:|---:|
| **Original `(4,)` Adam (`max_iter=300`)** | Original capacity-matched baseline | `25` | `False` (`300`) | `30.0% / 40.0%` | `0/5` | `62.0% ± 24.7%` | `62.6% ± 17.9%` |
| `Original (4,)` Adam (`max_iter=2000`) | Capacity-matched extended budget | `25` | `True` (`357`) | `31.7% / 46.0%` | `5/5` | `85.7% ± 30.2%` | `85.2% ± 22.5%` |
| `Control (4,)` Tanh (`max_iter=2000`) | 25-param smooth activation control | `25` | `True` (`1563`) | `100.0% / 100.0%` | `5/5` | `99.7% ± 0.8%` | `97.6% ± 3.6%` |
| `Control (4,)` ReLU + `StdScaler` (`2000`) | 25-param zero-mean input control | `25` | `True` (`1402`) | `100.0% / 100.0%` | `5/5` | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** |
| **Diagnostic A `(16,)` Adam (`300`)** | Tuned Classical MLP | `97` | `False` (`300`) | `100.0% / 91.0%` | `0/5` | `96.3% ± 3.8%` | `90.0% ± 4.9%` |
| **Diagnostic A `(16,)` Adam (`1000`)** | Tuned Classical MLP | `97` | `True` (`843`) | `100.0% / 100.0%` | `3/5` | `100.0% ± 0.0%` | `99.6% ± 0.5%` |
| **Diagnostic B `(32,)` Adam (`300`)** | Tuned Classical MLP | `193` | `False` (`300`) | `98.3% / 95.0%` | `0/5` | `99.0% ± 0.9%` | `92.4% ± 2.8%` |
| **Diagnostic B `(32,)` Adam (`1000`)** | Tuned Classical MLP | `193` | `True` (`680`) | `100.0% / 100.0%` | `5/5` | `100.0% ± 0.0%` | `100.0% ± 0.0%` |
| **Diagnostic C `(16, 8)` Adam (`300`)** | Tuned Classical MLP | `225` | `False` (`300`) | `100.0% / 96.0%` | `0/5` | `99.0% ± 1.5%` | `94.0% ± 4.4%` |
| **Diagnostic C `(16, 8)` Adam (`1000`)** | Tuned Classical MLP | `225` | `True` (`586`) | `100.0% / 100.0%` | `5/5` | `100.0% ± 0.0%` | `100.0% ± 0.0%` |
| **Diagnostic D `(16,)` L-BFGS (`1000`)** | Tuned Classical MLP | `97` | `True` (`16`) | `100.0% / 100.0%` | `5/5` | **`100.0% ± 0.0%`** | `99.8% ± 0.4%` |

*(Note: A broader 10-seed check recorded earlier in `experiments/additional_experiments/mlp_investigation_results.json` similarly found `0/10` converged at `iter=300` with `61.7% ± 20.1%` test accuracy `[40%, 99%]`, `10/10` at `100.0% ± 0.0%` with `StandardScaler` on `(4,)`, and `98.8% ± 2.4%` with `tanh` on `(4,)`.)*

---

## 3. Root Cause Explanation

The original `40%` Classical MLP result is explained **jointly by undertraining and configuration sensitivity**, **not** by a code bug in `ClassicalMLP` nor by insufficient 25-parameter model capacity:

1. **Systematic undertraining at `max_iter=300`:** Across all Adam `lr=0.001` architectures tested (`(4,)`, `(16,)`, `(32,)`, `(16, 8)`), **zero out of five seeds converged within 300 iterations** (`ConvergenceWarning` on every run).
2. **Dead-ReLU & uncentered-input instability at `hidden=(4,)` + `seed=42`:** Because PCA features are min–max scaled into `[0, π]` strictly for quantum `RY` angle encoding (non-negative means `[1.74, 1.55, 1.68, 1.27]`), `seed=42` initialized `2/4` ReLU units inactive and stalled cleanly on a flat `loss = 0.6914` saddle plateau even when `max_iter` was extended to `2000` (early stopping at iter `357`, `31.7%` val / `46.0%` test), whereas other seeds of `(4,)` converged up to `100.0%` (`5`-seed mean `85.7%` val).
3. **25-parameter classical capacity is already fully sufficient:** Keeping the exact `25` parameters (`hidden=(4,)`), standardizing inputs to zero mean (`StandardScaler`) or switching to smooth `tanh` eliminated ReLU collapse completely, yielding **`100.0% ± 0.0%`** (`ReLU+StdScaler`) and **`99.7% ± 0.8%`** (`tanh`) validation accuracy (`100.0%` on `seed=42`). Likewise, increasing width to Tuned Classical MLPs `(16,)`, `(32,)`, or `(16, 8)` with converged budgets achieved **`100.0% ± 0.0%` validation** (`99.6%–100.0%` test), matching Linear/RBF SVMs.

**Conclusion:** Keep the original `ClassicalMLP` (`30%` val / `40%` test) accurately labeled as the fixed undertrained `[0, π]`-encoded 25-parameter baseline, and do not interpret `40%` as evidence that classical neural networks fail on this 4-feature Fashion-MNIST subset.
