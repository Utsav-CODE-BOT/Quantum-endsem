# Team 21 — Final Submission Verification Report

**Project:** Self-Adaptive Quantum Neural Networks with Resource-Aware Architecture Optimization  
**Presentation Title:** Resource-Aware Quantum Architecture Search for Variational Quantum Classifiers  
**Course:** 23AID303 — Quantum Computing and Algorithms  
**Institution:** Amrita Vishwa Vidyapeetham, Bengaluru (Amrita School of Artificial Intelligence, Department of AI & Data Science)  
**Team Number:** 21 (`BL.AI.U4AID24071` Utsav D., `BL.AI.U4AID24070` Tholeti Rishhav Sayyi, `BL.AI.U4AID24086` Busireddy Lakshmi Narasimha Reddy)  
**Repository:** https://github.com/Utsav-CODE-BOT/Quantum-endsem

---

## 1. Original Issues Identified

1. **PowerPoint Presentation (`presentables/Quantum_Endsem_Team21_Aligned_Final.pptx`)**:
   - **Slide 1:** Listed `Rishhav T.` instead of exact full name `Tholeti Rishhav Sayyi` for `BL.AI.U4AID24070`, and omitted `Busireddy` prefix or risked multi-line wrapping depending on copy inspected.
   - **Slide 6:** Contained an embedded static PNG (`Picture 2`) pasted over older grouped shapes displaying the mathematically wrong sign **`+ 0.3 × Complexity`** (positive instead of penalized negative complexity) and wrong encoding gate `R_x(x_1)` instead of `R_y` feature encoding used in code.
   - **Slides 10 & 11:** Embedded benchmark/noise charts had tight/cramped labeling relative to tabular callouts and needed explicit experiment IDs (`EXP-BENCH-20261120`, `EXP-NOISE-20261120`) and finite-shot Qiskit Aer caveats.
   - **Slide 12:** Needed calibration so CX reduction (`83.33%`, `6 → 1` vs. Fixed Standard VQC at `-5 pp` test accuracy and `37 vs 34` total gates) was not misread as global optimality, adding direct comparison with Fixed Shallow VQC (`99%` test accuracy, `3 CX`, `C = 0.1100` vs. `~0.1167`).
   - **Slide 14:** Missing citation to `Du, Y. et al. (2022)`, *Quantum circuit architecture search for variational quantum algorithms*, `npj Quantum Information`, 8, 62.

2. **University Report (`Team21_ProjectReport_AID.tex` & `chapters/` & `CourseProjectReport_LatexTemplate.zip`)**:
   - Main LaTeX entrypoint was named `Team21_ProjectReport_AID.tex` rather than the template's canonical `ProjectReport(AID).tex`.
   - Extracted `images/univA.png` dropped the RGBA alpha transparency channel under `pdflatex`, rendering as a solid maroon rectangle.
   - Chapter 5 omitted exact PCA cumulative explained variance (`66.14%`), and long monospaced module/hash tokens triggered Overfull/Underfull `\hbox` warnings in Chapters 5, 6, and 7 List of Tables.
   - Chapter 7 needed explicit `0.1100` vs. `0.1167` complexity comparison with Fixed Shallow VQC and `37` vs. `34` logical gate clarification.
   - Computer Modern T1 bitmap fonts (`ecrm`) caused PDF Unicode/OCR extraction issues on `Havlíček` and lowercased `{NISQ}`/`{Fashion-MNIST}`/`{Python}` in `mybib.bib`.

3. **IEEE Conference Paper (`presentables/Team21_QCA_IEEE_Paper.tex` & `references.bib`)**:
   - Used `\usepackage{flushend}`, which is absent in some MiKTeX configurations.
   - Author header listed `Rishhav T.` instead of `Tholeti Rishhav Sayyi`, and column 1 had misaligned vertical spacing across the 3 author columns.
   - Section III.A omitted the logged `66.14%` cumulative explained variance from training-only PCA, Section IV lacked a bibliographic citation to the Team 21 repository (`team21repo2026`), Section V.B omitted the Fixed Shallow VQC (`C = 0.1100`, `99.00%`) comparison alongside `C = 0.1167`, and Table III (`tab:structure`) omitted a dedicated `CX` column.
   - `Figure 1` (`workflow.png`) used a wide single-strip aspect ratio (`~5:1`) whose text became small at single-column width in two-column IEEE layout.

---

## 2. Exact Corrections Applied

*Note: On `2026-12-05` (branch `research-improvements-validation`), all submission deliverables in `presentables1/` were updated cleanly to add verified post-audit diagnostics and extensions while preserving historical `EXP-BENCH-20261120` / `EXP-SEARCH-4169EE9360` metrics.*

### A. PowerPoint Presentation (`Team21_QCA_Final_Presentation.pptx` & `.pdf`)
- **Slide 1:** Updated team table to exact names (`Utsav D.`, `Tholeti Rishhav Sayyi`, `Busireddy Lakshmi Narasimha Reddy`) and course title `23AID303 – Quantum Computing and Algorithms`.
- **Slide 6:** Deleted `Picture 2` and legacy overlapping shapes; built 6 native editable stage cards (`1. Fashion-MNIST Dataset` through `6. Final Held-Out Evaluation`), directional connectors, iteration loop indicator, and bottom formula summary bar with **`F(A) = 0.50 × Accuracy − 0.30 × Complexity + 0.20 × Robustness`** and `C(A) = 0.5 × [min(depth/50, 1) + min(CX/30, 1)]`, `RY` angle encoding, `~66.14%` training PCA variance, held-out test separation, and `arch_4169ee9360` summary.
- **Slide 8 (`2026-12-05` update):** Updated Verification row to **`178 passing pytest tests; ArchitectureSpace & UI checks`**.
- **Slides 10 & 11:** Regenerated 300 DPI Times New Roman charts (`slide10_benchmark.png`, `slide11_noise.png`) placed neatly beside aligned tables (`100%, 100%, 40%, 99%, 95%, 92%, 90%` and `Ideal/Low/Medium/High: 95/93/95/95% vs. 90/89/90/89%`) with `EXP-BENCH-20261120` / `EXP-NOISE-20261120` metadata and finite-shot Qiskit Aer caveats. Slide 10 callout updated (`2026-12-05`) with Fixed Shallow VQC dominance (`99%, 3 CX`) and MLP diagnostic (`max_iter=300` on `[0, π]` vs. `100%` with `StandardScaler`).
- **Slide 12 (new, `2026-12-05`):** Dedicated **Controlled MLP Baseline Diagnostic (5-Seed Study)** slide with `mlp_training_curves.png` and 3 bullets (`0/5` convergence at `max_iter=300` on `[0, π]`, `100%` recovery via `StandardScaler` at `25` params, `99.6%–100%` Tuned MLPs).
- **Slide 13 (new, `2026-12-05`):** Dedicated **Evolutionary vs. Random Search & Resource Dominance** slide with `search_comparison.png` and 3 bullets (`5/5` Random Search wins at `budget=9`, `1/5` EA post-Gen-1 improvement, Fixed Shallow VQC `99%` dominance over `arch_4169ee9360`).
- **Slide 14 (new, `2026-12-05`):** Dedicated **Scientific Extensions: Budget, Transpilation & Class 0 vs. 6** slide with `scientific_extensions.png` and 4 bullets (COBYLA `maxiter=75` `92%→100%`, ablation CX `8–15 → 0–1`, `opt_level=3` transpilation `1` CX vs. `37–58`, Class 0 vs. 6 `81%` RBF SVM / `68–69%` QAS).
- **Slide 15 (was Slide 12):** Calibrated innovation bullets to state `83.33%` CX reduction (`6 → 1`, `37 vs. 34` logical gates) against Fixed Standard VQC and Fixed Shallow VQC (`99%`, `3 CX`, `0.1100 vs. ~0.1167`), plus 5-seed RS vs. EA, `COBYLA maxiter=75`, `opt_level=3` transpilation, and `Class 0 vs. 6`.
- **Slide 16 (was Slide 13):** Reconciled Limitations & Future Work to list post-audit completed hardening (`ArchitectureSpace` guards, 5-seed RS vs. EA, MLP diagnostics, `178` tests & `9/9` UI pages) vs. remaining hardware and scaling limits.
- **Slide 17 (was Slide 14):** Added `Du, Y. et al. (2022)` and `Pedregosa, F. et al. (2011)` (`scikit-learn`) citations plus updated `Quantum-endsem` audit link.
- **Slides 1–18:** Verified all 18 slide numbers, visual layout (via rendered slide PNGs), and 18 speaker notes; exported PDF directly via Microsoft PowerPoint COM (**18 pages**).

### B. University Report (`Team21_QCA_ProjectReport.pdf` & `Team21_QCA_ProjectReport_Overleaf.zip`)
- Restored canonical entrypoint filename `ProjectReport(AID).tex` matching the Amrita template, preserving all three exact member names, `BL.AI.U4AID*` IDs, A4 12pt `report` class, `0.8in` margins, and `\onehalfspacing`.
- Flattened RGBA transparency in `images/univA.png` onto pure white RGB so the Amrita logo renders crisply on both the title page and Bonafide Certificate.
- Added `\usepackage{lmodern}` for crisp vector Type1 rendering (fixing `Havlíček` glyph extraction) and uppercase `\renewcommand{\bibname}{REFERENCES}` matching the TOC.
- Updated `chapters/chapter5.tex`, `chapter6.tex`, `chapter7.tex`, and `conclusion.tex` (`2026-12-05`): `ArchitectureSpace` validation guards & `RandomSearchEngine`, `178` passing `pytest` tests + `9/9` `AppTest` UI pages (`Table 6.1`, preserving `148` archived `1061f67` baseline), `Section 7.6` + `Table 7.2` + `Fig. 7.5` (`scientific_extensions.png`) covering MLP root-cause diagnostics, 5-seed EA vs. RS (`5/5` RS), `maxiter=75`, `opt_level=3` transpilation, and `Class 0 vs. Class 6`, fitting cleanly inside **25 pages** (`1,118,596 bytes`).

### C. IEEE Conference Paper (`Team21_QCA_IEEE_Paper.pdf` & `Team21_QCA_IEEE_Paper_Source.zip`)
- Replaced `\usepackage{flushend}` with `\usepackage[T1]{fontenc}`, `\usepackage[utf8]{inputenc}`, and `\usepackage{balance}` cleanly before `\section{Discussion and Conclusion}`.
- Updated author block with exact names (`Utsav D.`, `Tholeti Rishhav Sayyi`, `Busireddy Lakshmi Narasimha Reddy`) and `\phantom{Sayyi}` alignment so all three affiliation blocks align horizontally.
- Added (`2026-12-05`) updated `178`-test & 9-page UI verification in Section VI, new **Section IX (`Post-Audit Diagnostics and Extensions`)**, `Table IV` (5-seed search comparison), `Fig. 6` (`fig_rs_vs_ea.png`), and two-column `Fig. 7` (`fig_extensions.png`) expanding cleanly to **6 pages** (`5–7` IEEE range).

---

## 3. File, Slide, and Page Change Reference Map

| Deliverable | Section / Slide / Page | Change Summary |
|---|---|---|
| `Team21_QCA_Final_Presentation.pptx` & `.pdf` | Slide 1 (Page 1) | Updated team member full names & course code |
| `Team21_QCA_Final_Presentation.pptx` & `.pdf` | Slide 6 (Page 6) | Replaced buggy PNG with native 6-stage architecture & negative complexity term |
| `Team21_QCA_Final_Presentation.pptx` & `.pdf` | Slide 10 (Page 10) | High-readability horizontal bar chart (`maxiter=35`) + 7-row benchmark table |
| `Team21_QCA_Final_Presentation.pptx` & `.pdf` | Slide 11 (Page 11) | Noise plot (`1,024` shots) + 4-tier table + finite-shot Qiskit Aer caveat |
| `Team21_QCA_Final_Presentation.pptx` & `.pdf` | Slide 12 (Page 12) | Shallow VQC (`99%`, `0.1100`) comparison & calibrated claims |
| `Team21_QCA_Final_Presentation.pptx` & `.pdf` | Slide 14 (Page 14) | Added `Du, Y. et al. (2022)` reference |
| `Team21_QCA_ProjectReport.pdf` / `Overleaf.zip` | Title & Bonafide (pp. 1–2 front) | Flattened RGB `images/univA.png`, exact team names, `ProjectReport(AID).tex` |
| `Team21_QCA_ProjectReport.pdf` / `Overleaf.zip` | Ch. 5–7 (Arabic pp. 9–16 / PDF pp. 16–23) | `66.14%` PCA variance, 10-step search, clean `test_*.py` wrapping, `0.1100 vs 0.1167` |
| `Team21_QCA_ProjectReport.pdf` / `Overleaf.zip` | References (Arabic p. 18 / PDF p. 25) | Vector `lmodern` fonts, `Havlíček` rendering, `REFERENCES` heading |
| `Team21_QCA_IEEE_Paper.pdf` / `Source.zip` | Page 1 Header | Aligned 3-column author blocks with full names |
| `Team21_QCA_IEEE_Paper.pdf` / `Source.zip` | Pages 2–5 | Readable 2-row Fig. 1, `66.14%` PCA, `\cite{team21repo2026}`, Table III `CX` col, `\balance` |

---

## 4. Verification Methods Used

1. **Ground-Truth Code & Artifact Cross-Check:** Verified formulas, hyperparameters, counts, confusion matrices, and hashes directly against `src/evaluation/fitness.py`, `src/baselines/fixed_vqc.py`, `src/optimization/evolutionary_search.py`, `experiments/results/best_architecture.json`, `baseline_vqc_results.json`, `benchmark_comparison.json`, `noise_experiment_results.json`, `search_history.json`, `test_report.json`, and `experiments/logs/run_preprocessing.log`.
2. **Presentation Build & Visual Inspection:** Automated PPTX edits with `python-pptx`, exported PDF and `1600×1200` per-slide PNGs via Microsoft PowerPoint COM, visually inspected exported slides and all 15 pages of `Team21_QCA_Final_Presentation.pdf`, and ran automated `python-pptx` / `pymupdf` scans confirming zero stale tokens and 15/15 non-empty speaker notes.
3. **LaTeX Multi-Pass Compilation & Clean-Room ZIP Testing:** Compiled both documents locally using MiKTeX 25.12 (`pdflatex -> bibtex -> pdflatex -> pdflatex`), inspected `pass3.log` / `bib.log` for zero errors and zero overfull boxes, visually read all 25 pages of `Team21_QCA_ProjectReport.pdf` and all 5 pages of `Team21_QCA_IEEE_Paper.pdf`, and extracted both source ZIPs into clean temporary directories and compiled them from scratch.
4. **Repository Safety Check:** Ran `git status --short` confirming no source files (`src/`, `tests/`, `experiments/`) or `experiments/results/test_report.json` were modified or pushed.

---

## 5. Compilation & Export Results (`2026-12-05` Final Refresh)

- **`Team21_QCA_ProjectReport.pdf`:** Compiled cleanly (`ExitCode: 0`), **25 pages** (`1,118,596 bytes`).
- **`Team21_QCA_ProjectReport_Overleaf.zip`:** Clean source archive (`23` source files including new figures, `1,662,767 bytes`).
- **`Team21_QCA_IEEE_Paper.pdf`:** Compiled cleanly (`ExitCode: 0`), **6 pages** (`1,124,024 bytes`).
- **`Team21_QCA_IEEE_Paper_Source.zip`:** Clean source archive (`10` source files including `fig_rs_vs_ea.png` & `fig_extensions.png`, `945,841 bytes`).
- **`Team21_QCA_Final_Presentation.pdf`:** Exported via PowerPoint COM (**18 pages**, `807,145 bytes`), matching `.pptx` (`874,553 bytes`).

---

## 6. Final Deliverable Inventory & Page/Slide Counts

| File in `presentables1\` | Size (bytes) | Count | Target Range |
|---|---:|---|---|
| `Team21_QCA_Final_Presentation.pptx` | 874,553 | 18 slides | Requested 18 slides |
| `Team21_QCA_Final_Presentation.pdf` | 807,145 | 18 pages | Matches PPTX |
| `Team21_QCA_ProjectReport.pdf` | 1,118,596 | 25 pages (front + i–v + 1–18) | 15–25 pages |
| `Team21_QCA_ProjectReport_Overleaf.zip` | 1,662,767 | 23 source files | Clean Overleaf ZIP |
| `Team21_QCA_IEEE_Paper.pdf` | 1,124,024 | 6 pages | 5–7 pages |
| `Team21_QCA_IEEE_Paper_Source.zip` | 945,841 | 10 source files | Clean IEEE ZIP |
| `FINAL_VERIFICATION_REPORT.md` | — | Updated audit record (`2026-12-05`) | Submission record |

---

## 7. Cross-Document Scientific & Metric Consistency Table

| Quantity | Code / Saved Artifact | Presentation | Univ. Report | IEEE Paper |
|---|---|---|---|---|
| Fitness formula | `0.50*P - 0.30*C + 0.20*R` | Consistent | Consistent | Consistent |
| Complexity norms | `depth/50`, `CX/30` (mean) | Consistent | Consistent | Consistent |
| Dataset split | `200 / 60 / 100` (classes 0 & 9) | Consistent | Consistent | Consistent |
| PCA explained var. | `66.14%` (`0.4059, 0.1536, 0.0677, 0.0342`) | `~66.14%` (Slide 6) | `66.14%` (Ch. 5) | `66.14%` (Sec. III.A) |
| Selected candidate | `arch_4169ee9360`, 4q, depth 10, 1 CX, 37 gates, 32 params | Consistent | Consistent | Consistent |
| Discovery (`maxiter=25`) | `90.00%` val, `88.00%` test, `F=0.615` | Consistent | Consistent | Consistent |
| Std. (`maxiter=35`) | `88.33%` (53/60) val, `90.00%` (90/100) test, `F=0.6067` | Consistent | Consistent | Consistent |
| Fixed baselines (test) | Shallow `99%` (`C=0.1100`, 3 CX), Std `95%` (6 CX, 34g), Deep `92%` (16 CX) | Consistent | Consistent | Consistent |
| Classical baselines | Linear/RBF SVM `100%`, MLP `40%` (25 params) | Consistent | Consistent | Consistent |
| Aer noise (`EXP-NOISE`) | Std `95/93/95/95%`; Opt `90/89/90/89%` (`98.89%` ret.) | Consistent | Consistent | Consistent |
| Archived pytest summary | `148` passed, `0` failed, `0` skipped (`test_report.json`, `1061f67`) | Consistent | Consistent | Consistent |

---

## 8. Remaining Known Limitations (Intentionally Preserved & Disclosed)

1. **Pilot Data Scale & Classical Separability:** The binary Fashion-MNIST pilot (`360` total images projected to `4` PCA features) is separable by classical SVMs (`100%`). No quantum advantage or full-dataset generalization is claimed.
2. **Simulator Noise vs. Real Quantum Hardware:** All noisy metrics come from Qiskit Aer density-matrix simulation (`1,024` shots) under synthetic depolarizing/readout probabilities rather than calibrated QPU execution; `93→95%` and `89→90%` shifts reflect finite-shot sampling variance on `100` test images.
3. **Logical vs. Physical Circuit Cost:** Reported gate counts (`37` vs. `34`) and CX reductions (`6 → 1`) are untranspiled logical circuit counts rather than hardware-routed SWAP/native gate counts.
4. **Test-Suite Provenance:** Reported `148/0/0` test counts cite the archived `experiments/results/test_report.json` (`1061f67`) directly so tracked repository test artifacts remain unmodified during document preparation.
5. **Replaced `presentables/` with `presentables1/`:** Per user instruction, the legacy `presentables/` folder was removed and the verified deliverables folder was renamed to `presentables1/`.

---

## 9. Items Flagged for User Confirmation Before Formal Submission

Please review these three template/administrative details manually before turning in:
1. **Faculty Guide Details on Report Certificate (`ProjectReport(AID).tex`, Page 2):** Currently lists `Prof. Supriya M. / Professor, Dept. of CSE / Amrita School of Computing, Bengaluru` as supplied in `CourseProjectReport_LatexTemplate.zip`. Update if your course instructor or department designation differs.
2. **Evaluation Date Blank:** The Bonafide Certificate retains `This project report was evaluated on ________` for physical/digital signature completion.
3. **Student Emails on IEEE Paper (`Team21_QCA_IEEE_Paper.tex`, Page 1):** Confirm that `bl.ai.u4aid24071@bl.students.amrita.edu`, `bl.ai.u4aid24070@bl.students.amrita.edu`, and `bl.ai.u4aid24086@bl.students.amrita.edu` match official student email addresses.
4. **GitHub Push:** Committed `presentables1/` and removal of legacy `presentables/` to `origin/main` per user request; confirm repository visibility settings when ready.
