# Phase 7: Controlled Scientific Extensions (A–E)

**Experiment Suite ID:** `SCI-EXT-20261205-122557-b4a49a`  
**Script:** `scripts/run_scientific_extensions.py`  
**Plot Script:** `scripts/plot_scientific_extensions.py`  
**Saved Results:** `experiments/results/improvements/scientific_extensions.json`  
**Summary Figure:** `experiments/figures/improvements/scientific_extensions.png`

All extensions were executed strictly independently of preserved historical experiments (`EXP-BENCH-20261120` and `EXP-SEARCH-4169EE9360`).

---

## Extension A: Fitness Weight Sensitivity (Validation Pool Only)

Evaluated across the 81-candidate multi-seed validation pool (`maxiter=25` with depolarizing noise model active) without touching held-out test labels:

| Weight Regime | Weights `(w_perf, w_comp, w_rob)` | Winning Arch | Fitness | Val Acc | CX Gates | Depth | Robustness |
|---|---|---|---|---:|---:|---:|---:|
| Original | `(0.50, 0.30, 0.20)` | `arch_7055e3ef89` | `0.664902` | `96.67%` | `0` | `5` | `0.9828` |
| Accuracy focused | `(0.70, 0.20, 0.10)` | `arch_78be90bdc9` | `0.774000` | `100.00%` | `3` | `8` | `1.0000` |
| Complexity focused | `(0.35, 0.50, 0.15)` | `arch_7055e3ef89` | `0.460759` | `96.67%` | `0` | `5` | `0.9828` |
| Noise focused | `(0.40, 0.20, 0.40)` | `arch_78be90bdc9` | `0.774000` | `100.00%` | `3` | `8` | `1.0000` |

**Finding:** Winner identity changes across weight choices (`arch_7055e3ef89` with `0` CX under complexity-heavy or balanced weights vs. `arch_78be90bdc9` with `3` CX and `100.0%` val accuracy under accuracy- or robustness-heavy weights).

---

## Extension B: COBYLA Optimizer Budget Sensitivity (`maxiter = 25, 35, 75`)

Trained on Class 0 vs. Class 9 (`seed=42`):

| Model | Params | CX | Depth | `maxiter=25` Val / Test | `maxiter=35` Val / Test | `maxiter=75` Val / Test |
|---|---:|---:|---:|---|---|---|
| Fixed Shallow VQC | 8 | 3 | 6 | `100.0%` / `99.0%` (`7.51s`) | `100.0%` / `99.0%` (`10.54s`) | `100.0%` / `99.0%` (`22.67s`) |
| Fixed Standard VQC | 24 | 6 | 12 | `95.00%` / `85.0%` (`15.64s`) | `98.33%` / `95.0%` (`20.97s`) | `100.0%` / `96.0%` (`45.46s`) |
| Fixed Deep VQC | 40 | 16 | 27 | `93.33%` / `92.0%` (`24.65s`) | `93.33%` / `92.0%` (`34.62s`) | `100.0%` / `100.0%` (`73.48s`) |
| Selected `arch_4169ee9360` | 32 | 1 | 10 | `83.33%` / `88.0%` (`16.36s`) | `88.33%` / `90.0%` (`22.83s`) | `95.00%` / `93.0%` (`48.94s`) |

**Finding:** Raising COBYLA from `35` to `75` iterations lifts **Fixed Deep VQC** from `92.0%` to **`100.0%` held-out test accuracy**, and lifts **`arch_4169ee9360`** from `90.0%` to **`93.0%`**. This directly shows that the lower standardized accuracy of deeper/32-parameter models at `maxiter=25–35` was strongly affected by COBYLA iteration budget under-convergence (barren plateaus remain unverified because gradient variance was not computed).

---

## Extension C: Fitness Component Ablation

Evaluated both by **reranking the 81-candidate validation pool** and by **running fresh Seed-42 EA searches (`maxiter=25`)**:

| Objective | Formula | Pool Rerank Top Arch (Val / CX / Depth) | Fresh EA Seed-42 Winner (Val / CX / Depth) |
|---|---|---|---|
| `Perf_only` | `ValAcc(A)` | `arch_d7d0ecd7e2` (`100.0%` / `15` / `18`) | `arch_931d59dd45` (`100.0%` / `8` / `19`) |
| `Perf_minus_Comp` | `0.50*ValAcc - 0.30*C(A)` | `arch_a1d9c24c2f` (`98.33%` / `0` / `7`) | `arch_4169ee9360` (`90.00%` / `1` / `10`) |
| `Perf_minus_Comp_plus_Rob` | `0.50*ValAcc - 0.30*C(A) + 0.20*R(A)` | `arch_7055e3ef89` (`96.67%` / `0` / `5`) | `arch_4169ee9360` (`90.00%` / `1` / `10`) |

**Finding:** Removing complexity/noise penalties causes accuracy-only search (`Perf_only`) to pick multi-CX circuits (`8–15` CX gates), whereas introducing `−0.30 × C(A)` drops two-qubit count to `0–1` CX gates.

---

## Extension D: Hardware-Aware Transpilation (`opt_level=3`, basis `rz/sx/x/cx`, `seed=42`)

*Note: Transpiled estimates under stated synthetic coupling maps (`Linear_4Q` and `T_HeavyHex_4Q_Subgraph`), NOT physical IBM QPU runs.*

| Model | Logical (Depth / CX) | `Linear_4Q` (Depth / CX / Total) | `T_HeavyHex_4Q` (Depth / CX / Total) |
|---|---|---|---|
| Fixed Shallow VQC | `6` / `3` | `13` / `3` / `43` | `20` / `6` / `46` |
| Fixed Standard VQC | `12` / `6` | `22` / `6` / `74` | `31` / `9` / `77` |
| Fixed Deep VQC | `27` / `16` | `84` / `58` / `166` | `84` / `37` / `145` |
| Selected `arch_4169ee9360` | `10` / `1` | `38` / `1` / `146` | `38` / `1` / `146` |

**Finding:** Heavy entangling ansätze (`Fixed Deep VQC`) suffer severe SWAP routing inflation (`16 -> 58` CX on Linear, `16 -> 37` CX on Heavy-Hex; depth `84`). By contrast, `arch_4169ee9360` retains `1` CX after transpilation on both coupling maps — **zero SWAP routing overhead** — though its `rx+ry` parameterized single-qubit rotations expand into `87 rz + 58 sx` native gates (`transpiled depth 38`), exceeding Shallow (`depth 13–20`) and Standard (`depth 22–31`) on native depth.

---

## Extension E: Harder Class Pair (`Class 0: T-shirt/top` vs. `Class 6: Shirt`)

Experiment ID `EXT-0VS6-20261205-122557-eeac2e` (`200 / 60 / 100` balanced, training-only PCA cumulative variance **`62.90%`**):

| Model | Val Accuracy | Test Accuracy | CX Gates | Depth |
|---|---:|---:|---:|---:|
| Linear SVM | `86.67%` | `80.00%` | — | — |
| RBF SVM | `88.33%` | `81.00%` | — | — |
| Original MLP `(4,)` `iter=300` | `85.00%` | `72.00%` | — | — |
| Tuned MLP `(16,)` `iter=1000` | `90.00%` | `77.00%` | — | — |
| Fixed Shallow VQC | `80.00%` | `73.00%` | `3` | `6` |
| Fixed Standard VQC | `71.67%` | `74.00%` | `6` | `12` |
| EA `0vs6` Winner (`arch_d05f2d3a1e`) | `80.00%` search / `76.67%` retrained | `69.00%` | `5` | `12` |
| RS `0vs6` Winner (`arch_8f1d6835d1`) | `83.33%` search / `78.33%` retrained | `68.00%` | `0` | `9` |

**Finding:** On visually overlapping apparel classes (`0 vs 6`), the `99–100%` linear separability ceiling of `0 vs 9` disappears completely: classical RBF/Linear SVMs reach `80–81%` test accuracy, tuned MLP reaches `77%`, fixed VQCs reach `73–74%`, and Random Search (`0.5897` fitness) again outperforms EA (`0.5390` fitness) under a 9-evaluation budget (`arch_8f1d6835d1` selects zero entanglement and overfits `83.33% -> 68.00%`).
