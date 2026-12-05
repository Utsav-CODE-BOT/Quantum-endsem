"""Standalone Experiment 1: Investigate Classical MLP 40% accuracy and benchmark VQC eval speed.

Preserves all existing source modules, checkpoints, and saved historical results.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ_ROOT))

from src.baselines.classical_nn import ClassicalMLP
from src.evaluation.classification_metrics import compute_classification_metrics


def load_data():
    data = np.load(PROJ_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz")
    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
    )


def inspect_single_mlp(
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
    use_standard_scaler: bool = False,
) -> dict[str, Any]:
    if use_standard_scaler:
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
    conv_warnings: list[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Xtr, y_train)
        for item in w:
            if issubclass(item.category, ConvergenceWarning):
                conv_warnings.append(str(item.message))
    fit_time = time.perf_counter() - t0

    tr_preds = clf.predict(Xtr)
    tr_probs = clf.predict_proba(Xtr)
    va_preds = clf.predict(Xva)
    va_probs = clf.predict_proba(Xva)
    te_preds = clf.predict(Xte)
    te_probs = clf.predict_proba(Xte)

    tr_rep = compute_classification_metrics(y_train, tr_preds, tr_probs)
    va_rep = compute_classification_metrics(y_val, va_preds, va_probs)
    te_rep = compute_classification_metrics(y_test, te_preds, te_probs)

    n_params = int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_))
    loss_curve = [round(float(x), 6) for x in getattr(clf, "loss_curve_", [])]

    # Hidden layer activation diagnostics for first hidden layer on test data (only for relu/tanh single layer inspect)
    z1 = Xte @ clf.coefs_[0] + clf.intercepts_[0]
    if activation == "relu":
        a1 = np.maximum(0.0, z1)
        dead_hidden_units_test = int(np.sum(np.all(a1 <= 0.0, axis=0)))
        dead_hidden_units_train = int(
            np.sum(np.all((Xtr @ clf.coefs_[0] + clf.intercepts_[0]) <= 0.0, axis=0))
        )
    else:
        dead_hidden_units_test = 0
        dead_hidden_units_train = 0

    return {
        "hidden_layer_sizes": list(hidden_layer_sizes),
        "activation": activation,
        "solver": solver,
        "alpha": alpha,
        "learning_rate_init": learning_rate_init if solver == "adam" else None,
        "max_iter": max_iter,
        "standard_scaled": use_standard_scaler,
        "seed": seed,
        "num_parameters": n_params,
        "n_iter": int(clf.n_iter_),
        "converged": len(conv_warnings) == 0 and int(clf.n_iter_) < max_iter,
        "convergence_warning": bool(conv_warnings),
        "initial_loss": loss_curve[0] if loss_curve else None,
        "final_loss": round(float(clf.loss_), 6),
        "best_loss": round(float(getattr(clf, "best_loss_", clf.loss_)), 6),
        "train_accuracy": round(tr_rep.accuracy, 4),
        "val_accuracy": round(va_rep.accuracy, 4),
        "test_accuracy": round(te_rep.accuracy, 4),
        "test_f1": round(te_rep.f1_macro, 4),
        "test_roc_auc": round(float(te_rep.roc_auc or 0.0), 4),
        "test_pred_class_counts": [int(np.sum(te_preds == 0)), int(np.sum(te_preds == 1))],
        "test_confusion_matrix": te_rep.confusion_matrix,
        "dead_hidden_units_train": dead_hidden_units_train,
        "dead_hidden_units_test": dead_hidden_units_test,
        "fit_time_seconds": round(fit_time, 4),
        "loss_curve_sample": loss_curve[:: max(1, len(loss_curve) // 10)] + ([loss_curve[-1]] if loss_curve else []),
    }


def summarize_group(runs: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [r["val_accuracy"] for r in runs]
    tests = [r["test_accuracy"] for r in runs]
    trains = [r["train_accuracy"] for r in runs]
    losses = [r["final_loss"] for r in runs]
    niters = [r["n_iter"] for r in runs]
    conv_cnt = sum(1 for r in runs if r["converged"])
    dead_cnt = sum(1 for r in runs if r["dead_hidden_units_train"] > 0)
    return {
        "n_seeds": len(runs),
        "num_parameters": runs[0]["num_parameters"],
        "converged_count": conv_cnt,
        "runs_with_dead_relu_train": dead_cnt,
        "n_iter_min_max_mean": [int(min(niters)), int(max(niters)), round(float(np.mean(niters)), 1)],
        "final_loss_min_max_mean": [round(float(min(losses)), 4), round(float(max(losses)), 4), round(float(np.mean(losses)), 4)],
        "train_acc_mean_std_min_max": [
            round(float(np.mean(trains)), 4),
            round(float(np.std(trains)), 4),
            round(float(min(trains)), 4),
            round(float(max(trains)), 4),
        ],
        "val_acc_mean_std_min_max": [
            round(float(np.mean(vals)), 4),
            round(float(np.std(vals)), 4),
            round(float(min(vals)), 4),
            round(float(max(vals)), 4),
        ],
        "test_acc_mean_std_min_max": [
            round(float(np.mean(tests)), 4),
            round(float(np.std(tests)), 4),
            round(float(min(tests)), 4),
            round(float(max(tests)), 4),
        ],
    }


def main() -> None:
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    # 1. Exact reproduction of baseline ClassicalMLP(hidden_layer_sizes=(4,), max_iter=300, seed=42)
    repo_mlp = ClassicalMLP(hidden_layer_sizes=(4,), activation="relu", alpha=0.001, max_iter=300, random_seed=42)
    repo_mlp.fit(X_train, y_train)
    repo_val = repo_mlp.evaluate(X_val, y_val)
    repo_test = repo_mlp.evaluate(X_test, y_test)
    repo_diag = inspect_single_mlp(
        X_train, y_train, X_val, y_val, X_test, y_test,
        hidden_layer_sizes=(4,), activation="relu", solver="adam",
        alpha=0.001, learning_rate_init=0.001, max_iter=300, seed=42,
    )

    assert round(repo_val.accuracy, 4) == repo_diag["val_accuracy"]
    assert round(repo_test.accuracy, 4) == repo_diag["test_accuracy"]

    # 2. Ablation settings across 10 seeds
    seeds = [42, 0, 1, 2, 3, 7, 11, 21, 99, 123]
    specs = [
        ("baseline_relu_h4_adam_lr0.001_iter300", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=300, use_standard_scaler=False)),
        ("relu_h4_adam_lr0.001_iter1000", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=1000, use_standard_scaler=False)),
        ("relu_h4_adam_lr0.001_iter3000", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=3000, use_standard_scaler=False)),
        ("relu_h4_adam_lr0.01_iter1000", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", learning_rate_init=0.01, max_iter=1000, use_standard_scaler=False)),
        ("relu_h4_lbfgs_iter1000", dict(hidden_layer_sizes=(4,), activation="relu", solver="lbfgs", learning_rate_init=0.001, max_iter=1000, use_standard_scaler=False)),
        ("tanh_h4_adam_lr0.001_iter300", dict(hidden_layer_sizes=(4,), activation="tanh", solver="adam", learning_rate_init=0.001, max_iter=300, use_standard_scaler=False)),
        ("tanh_h4_adam_lr0.001_iter2000", dict(hidden_layer_sizes=(4,), activation="tanh", solver="adam", learning_rate_init=0.001, max_iter=2000, use_standard_scaler=False)),
        ("relu_h4_scaled_adam_lr0.001_iter300", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=300, use_standard_scaler=True)),
        ("relu_h4_scaled_adam_lr0.001_iter2000", dict(hidden_layer_sizes=(4,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=2000, use_standard_scaler=True)),
        ("relu_h8_adam_lr0.001_iter300", dict(hidden_layer_sizes=(8,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=300, use_standard_scaler=False)),
        ("relu_h8_adam_lr0.001_iter2000", dict(hidden_layer_sizes=(8,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=2000, use_standard_scaler=False)),
        ("relu_h16_adam_lr0.001_iter300", dict(hidden_layer_sizes=(16,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=300, use_standard_scaler=False)),
        ("relu_h16_adam_lr0.001_iter2000", dict(hidden_layer_sizes=(16,), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=2000, use_standard_scaler=False)),
        ("relu_h8_4_adam_lr0.001_iter300", dict(hidden_layer_sizes=(8, 4), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=300, use_standard_scaler=False)),
        ("relu_h8_4_adam_lr0.001_iter2000", dict(hidden_layer_sizes=(8, 4), activation="relu", solver="adam", learning_rate_init=0.001, max_iter=2000, use_standard_scaler=False)),
    ]

    all_results: dict[str, Any] = {
        "experiment_id": "EXP-FOLLOWUP-MLP-DIAGNOSTIC",
        "dataset_feature_stats": {
            "train_min": [round(float(x), 4) for x in X_train.min(axis=0)],
            "train_max": [round(float(x), 4) for x in X_train.max(axis=0)],
            "train_mean": [round(float(x), 4) for x in X_train.mean(axis=0)],
            "train_std": [round(float(x), 4) for x in X_train.std(axis=0)],
        },
        "reproduced_repo_baseline_seed42": repo_diag,
        "configs": {},
    }

    print("=" * 105)
    print(f"{'Configuration':<38} | {'Params':>6} | {'Conv':>5} | {'DeadU':>5} | {'Loss(mean)':>10} | {'Val Acc(mean±sd)':>16} | {'Test Acc(mean±sd [min,max])'}")
    print("=" * 105)

    for cname, kw in specs:
        runs = [
            inspect_single_mlp(X_train, y_train, X_val, y_val, X_test, y_test, seed=s, **kw)
            for s in seeds
        ]
        summary = summarize_group(runs)
        all_results["configs"][cname] = {
            "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
            "summary": summary,
            "per_seed": runs,
        }
        va_m, va_s = summary["val_acc_mean_std_min_max"][:2]
        te_m, te_s, te_min, te_max = summary["test_acc_mean_std_min_max"]
        print(
            f"{cname:<38} | {summary['num_parameters']:>6} | {summary['converged_count']:>2}/{len(seeds):<2} | "
            f"{summary['runs_with_dead_relu_train']:>2}/{len(seeds):<2} | {summary['final_loss_min_max_mean'][2]:>10.4f} | "
            f"{va_m*100:5.1f}% ± {va_s*100:4.1f}%   | "
            f"{te_m*100:5.1f}% ± {te_s*100:4.1f}% [{te_min*100:5.1f}%, {te_max*100:5.1f}%]"
        )

    out_path = PROJ_ROOT / "experiments" / "additional_experiments" / "mlp_investigation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()
