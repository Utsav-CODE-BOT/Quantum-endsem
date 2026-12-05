# Document & Presentables Update Checklist (Phase 14)

**Status:** **APPLIED** — All recommended post-audit updates have been integrated cleanly into `presentables1/` (`Team21_QCA_Final_Presentation.pptx`/`.pdf` expanded to **18 slides** with dedicated diagnostic & extension slides, `Team21_QCA_IEEE_Paper.pdf` + `Source.zip` at **6 pages**, and `Team21_QCA_ProjectReport.pdf` + `Overleaf.zip` at **25 pages**), while preserving all historical `experiments/results/` baseline JSONs/checkpoints intact.

If you decide to incorporate the post-audit experimental improvements into `presentables1/` while preserving template limits (**15 slides** for PPTX, **`<= 25` pages** for the AID Project Report, **`5–7` pages** for the IEEE Paper):

---

## 1. Fixes Already Reconciled in Code & Repo Docs (Apply to `presentables1/` if updating)

| Location | Legacy / Ambiguous Claim | Corrected Statement (Verified) |
|---|---|---|
| Architecture Comparison / Overview | Claiming `arch_4169ee9360` reduces trainable parameters (`-33.3%`) or total gates alongside CX (`-83.3%`) | State explicitly: **CX `-83.33%` (`6 -> 1`), logical depth `-16.67%` (`12 -> 10`), parameters `+33.33%` (`24 -> 32`), total gates `+8.82%` (`34 -> 37`), test accuracy `95% -> 90%` (`-5 pp`)**. Note that `Fixed Shallow VQC` achieves higher test accuracy (`99%`) and shallower depth (`6`). |
| Evolutionary Search Hyperparameters | Any stale draft listing `k=2`, `[1, 6]` layers, `[1, 3]` freq, or `1` elite | Verify all docs state **`pop=6`, `gens=3`, `elite=2`, tournament `k=3`, `p_cx=0.7`, `p_mut=0.3`, `layers in [1, 4]`, `entanglement_freq in [1, 2]`** (already reconciled in `docs/methodology.md`). |
| Classical MLP `40%` Baseline Explanation | Treating 40% MLP accuracy as evidence that classical neural networks fail on 4-PCA features | Clarify that **25-param `ReLU (4,)` at `iter=300` failed to converge (`0/5` seeds, `2/4` dead ReLU units on seed 42 at `[0, π]` inputs)**; with centered inputs (`StandardScaler`), `tanh`, or `(16,)` tuned convergence, MLPs reach **`99.6%–100.0%` test accuracy**. |

---

## 2. New Scientific Additions Recommended (Compact Fits Only)

1. **Multi-Seed Search vs. Random Search Caveat (Report Chapter 5 / IEEE Section IV / Slide 11 & 13 notes):**
   - Report the 5-seed benchmark (`budget=9`, `maxiter=25`): **Random Search outperformed Evolutionary Search on 5/5 seeds** on validation fitness (`0.6529 ± 0.0107` vs. `0.6366 ± 0.0220`), while EA improved beyond Gen 1 on only `1/5` seeds because `pop=6, gens=3` severely constrains evolutionary exploitation.
   - Recommend quoting **multi-seed search as a controlled limitation & future-work item (`larger pop/gens budget + held-out test regularization`)** rather than removing historical `EXP-BENCH-20261120`.
2. **COBYLA Budget Sensitivity & Transpilation Nuance (Report Chapter 5/6 / IEEE Section IV/V):**
   - Cite Extension B (`maxiter=75`): `Fixed Deep VQC` climbs from `92% -> 100%` test accuracy (`arch_4169ee9360`: `90% -> 93%`), proving COBYLA under-budgeting explained part of Deep VQC's lower `maxiter=35` accuracy.
   - Cite Extension D (`opt_level=3` on `Linear_4Q` & `HeavyHex_4Q`): `arch_4169ee9360` avoids SWAP overhead completely (`1` transpiled CX vs `37–58` CX for `Deep VQC`), while increasing native 1-qubit depth (`38` vs `13–22` for Shallow/Standard).
3. **Harder Task Extension (`Class 0 vs Class 6`, Report Chapter 5/6 / IEEE Section V):**
   - Contrast `0 vs 9` (`99–100%` saturated linear baseline) against `Class 0 (T-shirt) vs Class 6 (Shirt)` (`80–81%` SVM, `77%` Tuned MLP, `73–74%` Fixed VQC, `68–69%` Search winners), proving that VQC vs. classical separability depends strongly on class pair difficulty.
4. **Validation Guard Fix (Report Chapter 3 Implementation / Slide 14–15 Future Work):**
   - Note that `ArchitectureSpace.validate()` boolean/membership guards were tightened with 21 unit regression tests (`tests/test_architecture_generator.py`) and a fair `RandomSearchEngine` baseline was added (`src/optimization/random_search.py`).

---

## 3. Page / Slide Budget Check Before Editing `presentables1/`

- **PPTX:** Keep exactly **15 slides** — fold Random Search & `0 vs 6` takeaways into existing **Slide 11/12/13 (Limitations & Future Work)** or speaker notes; swap in clean figures from `experiments/figures/improvements/` only if refreshing results slides.
- **AID Report (`<= 25` pages):** Replace or add concise tables in **Chapter 5 (Results & Discussion)** and **Chapter 6 (Conclusion & Future Work)** without expanding beyond 25 pages.
- **IEEE Paper (`5–7` pages):** Update **Section IV (Experimental Results)** and **Section V (Limitations & Conclusion)** concisely to stay strictly within 6–7 pages.
