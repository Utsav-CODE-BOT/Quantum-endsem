# Phase 2 Report — Architecture Validation Bug Fix

**Module Fixed:** `src/optimization/architecture_space.py` (`ArchitectureSpace.validate`)  
**Regression Tests Added:** `tests/test_architecture_generator.py`  
**Isolated Test Report Support:** `tests/conftest.py` (`QAS_TEST_REPORT_PATH`)

---

## 1. Exact Bug & Root Cause

In `src/optimization/architecture_space.py` (original lines 76–79):

```python
if config.entanglement_freq not in self.entanglement_freq_options and config.entanglement_freq <= 0:
    raise ArchitectureValidationError(
        f"Invalid entanglement_freq {config.entanglement_freq}"
    )
```

- **Root Cause:** Joining the two clauses with `and` required a candidate's `entanglement_freq` to be **both** absent from `self.entanglement_freq_options` (`(1, 2)`) **and** non-positive (`<= 0`). Consequently, any unsupported positive integer such as `entanglement_freq = 3`, `4`, or `99` passed validation silently.
- **Related Hardcoded Gaps:**
  - `rotation_gates` only checked element membership in `("rx", "ry", "rz")`, allowing single unsupported combinations like `("rx",)` or `("rz", "ry")` outside `self.rotation_gate_options`.
  - `feature_rotation` and `measurement_strategy` validated against hardcoded tuples rather than `self.feature_rotation_options` and `self.measurement_strategies`.
  - Integer checks (`num_qubits`, `num_layers`, `entanglement_freq`) did not exclude Python `bool` values (`True == 1` in Python equality/membership) or `None` configurations.

---

## 2. Minimal Code Correction Applied

Updated `ArchitectureSpace.validate()` in `src/optimization/architecture_space.py` so every architectural attribute strictly enforces the configured `ArchitectureSpace` options:
- Rejects `None` configs and `bool` values passed for integer fields (`num_qubits`, `num_layers`, `entanglement_freq`).
- Strictly checks `config.entanglement_freq in self.entanglement_freq_options` (`(1, 2)` by default) using `not in` rather than `<= 0`.
- Enforces `rotation_gates` combinations against normalized `self.rotation_gate_options`.
- Enforces `feature_rotation` against `self.feature_rotation_options` and `measurement_strategy` against `self.measurement_strategies`.
- Preserves the exact default search space bounds (no search space expansion).

Additionally, `tests/conftest.py` now checks optional environment variable `QAS_TEST_REPORT_PATH` (defaulting to `experiments/results/test_report.json`) so branch verification runs do not overwrite the preserved historical `1061f67` report.

---

## 3. Regression Tests Added & Executed Results

Added `21` parametrized/unit cases to `TestArchitectureSpace` in `tests/test_architecture_generator.py`:
- Valid `entanglement_freq` values `1` and `2` accepted.
- Invalid `entanglement_freq` values `0`, `-1`, `-5`, `3`, `4`, `99`, and `True` rejected.
- Invalid `num_layers` (`0`, `-1`, `6`, `10`) rejected.
- Unsupported `rotation_gates` combinations (`()`, `("u3",)`, `("rx",)`, `("ry", "ry")`, `("rz", "ry")`) rejected.
- Unsupported `feature_rotation="rx"` and `measurement_strategy="single_qubit"` rejected when outside configured defaults.
- `None` config rejected.
- Historical valid configurations (`arch_4169ee9360`, Fixed Shallow/Standard/Deep VQCs) verified passing.

### Executed Test Commands & Results
1. **Focused Suite (`.\.venv\Scripts\pytest.exe tests\test_architecture_generator.py -v`):**
   - `28 passed, 0 failed, 0 skipped` (exit code `0`).
2. **Full Regression Suite (`.\.venv\Scripts\pytest.exe tests\ -v` with `QAS_TEST_REPORT_PATH=experiments/results/improvements/test_report_phase2.json`):**
   - **`169 passed, 0 failed, 0 skipped` in `32.89s`** (exit code `0`).
   - Preserved `experiments/results/test_report.json` unchanged.
