"""Phase 3: Controlled Classical MLP Baseline Diagnostic Suite.

Reproduces ClassicalMLP (hidden=(4,), 25 params, ReLU, Adam, max_iter=300, seed=42)
without altering src/baselines/classical_nn.py or saved historical benchmarks, then evaluates:
- Original: (4,) Adam at max_iter=300 and extended budgets (1000, 3000) + tanh / StandardScaler controls
- Diagnostic A: (16,) Adam
- Diagnostic B: (32,) Adam
- Diagnostic C: (16, 8) Adam
- Diagnostic D: (16,) L-BFGS

Hyperparameter/configuration selection relies strictly on validation accuracy;
held-out test metrics are reported only for predefined final/diagnostic inspection.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

from src.baselines.classical_nn import ClassicalMLP
from src.evaluation.classification_metrics import compute_classification_metrics
from src.utils.experiment_id import generate_experiment_id


def run_mlp_config(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden_layer_sizes: tuple[int, ...],
    activation: str = "relu",
    solver: str = "adam",
    alpha: float = 0.001,
    learning_rate_init: float = 0.001,
    max_iter: int = 300,
    seed: int = 42,
    standardize: bool = False,
) -> dict[str, Any]:
    if standardize:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train)
        Xva = scaler.transform(X_val)
        Xte = scaler.transform(X_test)
    else:
        Xtr, Xva, Xte = X_train, X_val, X_test

    kwargs: dict[str, Any] = {
        "hidden_layer_sizes": hidden_layer_sizes,
        "activation": activation,
        "alpha": alpha,
        "max_iter": max_iter,
        "random_state": seed,
        "solver": solver,
    }
    if solver == "adam":
        kwargs["learning_rate_init"] = learning_rate_init
        kwargs["early_stopping"] = False

    clf = MLPClassifier(**kwargs)
    conv_msgs: list[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Xtr, y_train)
        for item in caught:
            if issubclass(item.category, ConvergenceWarning):
                conv_msgs.append(str(item.message))
    elapsed = time.perf_counter() - t0

    tr_preds, tr_probs = clf.predict(Xtr), clf.predict_proba(Xtr)
    va_preds, va_probs = clf.predict(Xva), clf.predict_proba(Xva)
    te_preds, te_probs = clf.predict(Xte), clf.predict_proba(Xte)

    tr_rep = compute_classification_metrics(y_train, tr_preds, tr_probs)
    va_rep = compute_classification_metrics(y_val, va_preds, va_probs)
    te_rep = compute_classification_metrics(y_test, te_preds, te_probs)

    n_params = int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_))
    loss_curve = [float(v) for v in getattr(clf, "loss_curve_", [])]

    z1_tr = Xtr @ clf.coefs_[0] + clf.intercepts_[0]
    dead_units_tr = int(np.sum(np.all(np.maximum(0.0, z1_tr) <= 0.0, axis=0))) if activation == "relu" else 0

    return {
        "hidden_layer_sizes": list(hidden_layer_sizes),
        "activation": activation,
        "solver": solver,
        "learning_rate_init": learning_rate_init if solver == "adam" else None,
        "alpha": alpha,
        "max_iter": max_iter,
        "standardized_features": standardize,
        "seed": seed,
        "num_parameters": n_params,
        "n_iter": int(clf.n_iter_),
        "converged": len(conv_msgs) == 0 and int(clf.n_iter_) < max_iter,
        "convergence_warning": bool(conv_msgs),
        "initial_loss": round(loss_curve[0], 6) if loss_curve else None,
        "final_loss": round(float(clf.loss_), 6),
        "train_accuracy": round(tr_rep.accuracy, 4),
        "val_accuracy": round(va_rep.accuracy, 4),
        "val_precision": round(va_rep.precision_macro, 4),
        "val_recall": round(va_rep.recall_macro, 4),
        "val_f1": round(va_rep.f1_macro, 4),
        "val_confusion_matrix": va_rep.confusion_matrix,
        "test_accuracy": round(te_rep.accuracy, 4),
        "test_precision": round(te_rep.precision_macro, 4),
        "test_recall": round(te_rep.recall_macro, 4),
        "test_f1": round(te_rep.f1_macro, 4),
        "test_roc_auc": round(float(te_rep.roc_auc or 0.0), 4),
        "test_confusion_matrix": te_rep.confusion_matrix,
        "test_predicted_counts": [int(np.sum(te_preds == 0)), int(np.sum(te_preds == 1))],
        "val_predicted_counts": [int(np.sum(va_preds == 0)), int(np.sum(va_preds == 1))],
        "dead_hidden_units_train": dead_units_tr,
        "training_time_seconds": round(elapsed, 4),
        "loss_curve": [round(x, 6) for x in loss_curve],
    }


def summarize_seeds(runs: list[dict[str, Any]]) -> dict[str, Any]:
    val_accs = np.array([r["val_accuracy"] for r in runs], dtype=float)
    test_accs = np.array([r["test_accuracy"] for r in runs], dtype=float)
    losses = np.array([r["final_loss"] for r in runs], dtype=float)
    return {
        "n_seeds": len(runs),
        "num_parameters": runs[0]["num_parameters"],
        "converged_runs": sum(1 for r in runs if r["converged"]),
        "dead_relu_runs": sum(1 for r in runs if r["dead_hidden_units_train"] > 0),
        "val_acc_mean": round(float(val_accs.mean()), 4),
        "val_acc_std": round(float(val_accs.std(ddof=1)), 4) if len(runs) > 1 else 0.0,
        "val_acc_min": round(float(val_accs.min()), 4),
        "val_acc_max": round(float(val_accs.max()), 4),
        "test_acc_mean": round(float(test_accs.mean()), 4),
        "test_acc_std": round(float(test_accs.std(ddof=1)), 4) if len(runs) > 1 else 0.0,
        "test_acc_min": round(float(test_accs.min()), 4),
        "test_acc_max": round(float(test_accs.max()), 4),
        "final_loss_mean": round(float(losses.mean()), 4),
    }


def plot_training_curves(seed42_runs: dict[str, dict[str, Any]], out_path: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)

    # Panel A: Adam loss curves on seed 42
    ax = axes[0]
    plot_items = [
        ("Original (4,) Adam iter=300 [25p]", "original_h4_adam_300", "#B03A2E", "-"),
        ("Original (4,) Adam iter=2000 [25p]", "original_h4_adam_2000", "#D68910", ":"),
        ("Diagnostic A (16,) Adam iter=1000 [97p]", "diag_A_h16_adam_1000", "#2874A6", "--"),
        ("Diagnostic B (32,) Adam iter=1000 [193p]", "diag_B_h32_adam_1000", "#1B4F72", "-."),
        ("Diagnostic C (16,8) Adam iter=1000 [225p]", "diag_C_h16_8_adam_1000", "#1E8449", "-"),
    ]
    for label, key, col, ls in plot_items:
        r = seed42_runs[key]
        lc = r["loss_curve"]
        ax.plot(np.arange(1, len(lc) + 1), lc, label=f"{label} (val={r['val_accuracy']*100:.1f}%)", color=col, linestyle=ls, linewidth=1.7)
    ax.axhline(np.log(2), color="#555555", linestyle=":", linewidth=1.0, label="ln(2)=0.693 (chance baseline)")
    ax.set_xlabel("Training Iteration", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Seed 42 Training Loss Trajectories", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.2, loc="upper right", frameon=True)

    # Panel B: 25-param scaling / activation controls on seed 42
    ax2 = axes[1]
    ctrl_items = [
        ("Original ReLU (4,) iter=300", "original_h4_adam_300", "#B03A2E", "-"),
        ("Original ReLU (4,) iter=2000", "original_h4_adam_2000", "#D68910", ":"),
        ("Control: Tanh (4,) iter=2000 [25p]", "control_h4_tanh_2000", "#2874A6", "--"),
        ("Control: ReLU (4,) + StdScaler [25p]", "control_h4_scaled_2000", "#1E8449", "-."),
    ]
    for label, key, col, ls in ctrl_items:
        r = seed42_runs[key]
        lc = r["loss_curve"]
        ax2.plot(np.arange(1, len(lc) + 1), lc, label=f"{label} (val={r['val_accuracy']*100:.1f}%)", color=col, linestyle=ls, linewidth=1.7)
    ax2.axhline(np.log(2), color="#555555", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Training Iteration", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Cross-Entropy Loss", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) 25-Parameter (4,) Diagnostics (Seed 42)", fontsize=10.0, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.4, loc="upper right", frameon=True)

    fig.suptitle("Phase 3 Controlled MLP Training & Convergence Diagnostics", fontsize=10.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrices(seed42_runs: dict[str, dict[str, Any]], out_path: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    panels = [
        ("Original (4,) Adam\n(iter=300, 25p)\nTest Acc: 40.0%", seed42_runs["original_h4_adam_300"]["test_confusion_matrix"], "Reds"),
        ("Diagnostic A (16,) Adam\n(iter=1000, 97p)\nTest Acc: " + f"{seed42_runs['diag_A_h16_adam_1000']['test_accuracy']*100:.1f}%", seed42_runs["diag_A_h16_adam_1000"]["test_confusion_matrix"], "Blues"),
        ("Diagnostic D (16,) L-BFGS\n(iter=1000, 97p)\nTest Acc: " + f"{seed42_runs['diag_D_h16_lbfgs_1000']['test_accuracy']*100:.1f}%", seed42_runs["diag_D_h16_lbfgs_1000"]["test_confusion_matrix"], "Greens"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), dpi=300)
    for ax, (title, cm_list, cmap) in zip(axes, panels):
        cm = np.array(cm_list)
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=50)
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                ax.text(j, i, str(val), ha="center", va="center", fontsize=12, fontweight="bold", color="white" if val > 28 else "#111111")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["T-shirt (0)", "Boot (9)"], fontsize=8.0)
        ax.set_yticklabels(["T-shirt (0)", "Boot (9)"], fontsize=8.0)
        ax.set_xlabel("Predicted", fontsize=8.5, fontweight="bold")
        ax.set_ylabel("True", fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
    fig.suptitle("Test Confusion Matrices (Seed 42): Original vs. Tuned Classical MLP Diagnostics", fontsize=10.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = np.load(PROJ_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # Step 1: Verify exact reproduction with ClassicalMLP wrapper
    repo_mlp = ClassicalMLP(hidden_layer_sizes=(4,), activation="relu", alpha=0.001, max_iter=300, random_seed=42)
    repo_mlp.fit(X_train, y_train)
    repo_val = repo_mlp.evaluate(X_val, y_val)
    repo_test = repo_mlp.evaluate(X_test, y_test)

    specs = [
        ("original_h4_adam_300", "Capacity-matched baseline (25 params)", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", max_iter=300, standardize=False)),
        ("original_h4_adam_2000", "Capacity-matched extended budget (25 params)", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", max_iter=2000, standardize=False)),
        ("control_h4_tanh_2000", "25-param smooth activation control (tanh)", dict(hidden_layer_sizes=(4,), activation="tanh", solver="adam", max_iter=2000, standardize=False)),
        ("control_h4_scaled_2000", "25-param zero-mean input control (StandardScaler)", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", max_iter=2000, standardize=True)),
        ("diag_A_h16_adam_300", "Diagnostic A (16,) Adam iter=300", dict(hidden_layer_sizes=(16,), activation="relu", solver="adam", max_iter=300, standardize=False)),
        ("diag_A_h16_adam_1000", "Diagnostic A Tuned (16,) Adam iter=1000", dict(hidden_layer_sizes=(16,), activation="relu", solver="adam", max_iter=1000, standardize=False)),
        ("diag_B_h32_adam_300", "Diagnostic B (32,) Adam iter=300", dict(hidden_layer_sizes=(32,), activation="relu", solver="adam", max_iter=300, standardize=False)),
        ("diag_B_h32_adam_1000", "Diagnostic B Tuned (32,) Adam iter=1000", dict(hidden_layer_sizes=(32,), activation="relu", solver="adam", max_iter=1000, standardize=False)),
        ("diag_C_h16_8_adam_300", "Diagnostic C (16,8) Adam iter=300", dict(hidden_layer_sizes=(16, 8), activation="relu", solver="adam", max_iter=300, standardize=False)),
        ("diag_C_h16_8_adam_1000", "Diagnostic C Tuned (16,8) Adam iter=1000", dict(hidden_layer_sizes=(16, 8), activation="relu", solver="adam", max_iter=1000, standardize=False)),
        ("diag_D_h16_lbfgs_1000", "Diagnostic D Tuned (16,) L-BFGS", dict(hidden_layer_sizes=(16,), activation="relu", solver="lbfgs", max_iter=1000, standardize=False)),
    ]
    seeds = [42, 123, 2024, 2025, 2026]

    results: dict[str, Any] = {
        "experiment_id": generate_experiment_id("MLP-DIAG"),
        "dataset_audit": {
            "train_shape": list(X_train.shape),
            "val_shape": list(X_val.shape),
            "test_shape": list(X_test.shape),
            "train_class_balance": [int(np.sum(y_train == 0)), int(np.sum(y_train == 1))],
            "val_class_balance": [int(np.sum(y_val == 0)), int(np.sum(y_val == 1))],
            "test_class_balance": [int(np.sum(y_test == 0)), int(np.sum(y_test == 1))],
            "feature_min": [round(float(x), 4) for x in X_train.min(axis=0)],
            "feature_max": [round(float(x), 4) for x in X_train.max(axis=0)],
            "feature_mean": [round(float(x), 4) for x in X_train.mean(axis=0)],
        },
        "repo_wrapper_reproduction": {
            "val_accuracy": round(repo_val.accuracy, 4),
            "test_accuracy": round(repo_test.accuracy, 4),
            "test_f1": round(repo_test.f1_macro, 4),
            "num_parameters": repo_mlp.num_parameters,
        },
        "configurations": {},
    }

    seed42_runs: dict[str, dict[str, Any]] = {}
    for key, role, kw in specs:
        runs = [run_mlp_config(X_train, y_train, X_val, y_val, X_test, y_test, seed=s, **kw) for s in seeds]
        # Strip full loss_curve in per-seed JSON except seed 42 sample to keep file readable
        seed42_runs[key] = runs[0]
        compact_runs = []
        for r in runs:
            cr = dict(r)
            lc = cr.pop("loss_curve")
            cr["loss_curve_sample"] = lc[:: max(1, len(lc) // 10)] + ([lc[-1]] if lc else []) if lc else []
            compact_runs.append(cr)
        results["configurations"][key] = {
            "role": role,
            "summary": summarize_seeds(runs),
            "per_seed": compact_runs,
        }

    # Check exact agreement with repo wrapper
    assert seed42_runs["original_h4_adam_300"]["val_accuracy"] == results["repo_wrapper_reproduction"]["val_accuracy"]
    assert seed42_runs["original_h4_adam_300"]["test_accuracy"] == results["repo_wrapper_reproduction"]["test_accuracy"]

    out_json = PROJ_ROOT / "experiments" / "results" / "improvements" / "mlp_diagnostics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    fig_dir = PROJ_ROOT / "experiments" / "figures" / "improvements"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(seed42_runs, fig_dir / "mlp_training_curves.png")
    plot_confusion_matrices(seed42_runs, fig_dir / "mlp_confusion_matrices.png")

    print(f"{'Config Key':<26} | {'Params':>6} | {'Conv':>4} | {'Val (mean±sd)':>15} | {'Test (mean±sd)':>15} | {'Seed42 Val/Test'}")
    print("-" * 92)
    for key, _, _ in specs:
        sm = results["configurations"][key]["summary"]
        r42 = seed42_runs[key]
        print(
            f"{key:<26} | {sm['num_parameters']:>6} | {sm['converged_runs']:>1}/{sm['n_seeds']}  | "
            f"{sm['val_acc_mean']*100:5.1f}% ± {sm['val_acc_std']*100:4.1f}% | "
            f"{sm['test_acc_mean']*100:5.1f}% ± {sm['test_acc_std']*100:4.1f}% | "
            f"{r42['val_accuracy']*100:5.1f}% / {r42['test_accuracy']*100:5.1f}% (loss={r42['final_loss']:.4f})"
        )


if __name__ == "__main__":
    main()
