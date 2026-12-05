"""Standalone Experiment 3: Accuracy-vs-Complexity comparison across fixed and selected VQCs.

Compares Fixed Shallow, Fixed Standard, Fixed Deep, and Search-Selected VQCs on:
- Validation and Test Accuracy
- Two-qubit CX gate count
- Circuit depth, total logical gates, trainable parameters, complexity C(A), and validation fitness F(A)
- Pareto non-dominance over (Test Accuracy ↑, CX Gates ↓, Circuit Depth ↓)

Preserves existing benchmark_comparison.json and checkpoints untouched; cross-checks against saved JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ_ROOT))

from src.baselines.fixed_vqc import (
    create_fixed_deep_vqc,
    create_fixed_shallow_vqc,
    create_fixed_standard_vqc,
)
from src.evaluation.fitness import FitnessCalculator
from src.evaluation.noise_evaluator import NoiseEvaluator, NoiseModelConfig
from src.quantum.vqc_model import ConfigurableVQC
from src.utils.seed_manager import SeedManager


def pareto_non_dominated(rows: list[dict[str, Any]]) -> dict[str, bool]:
    """Identify Pareto non-dominated models for maximizing test_accuracy and minimizing cx_gates and depth."""
    flags: dict[str, bool] = {}
    for a in rows:
        dominated = False
        for b in rows:
            if b["model_name"] == a["model_name"]:
                continue
            no_worse = (
                b["test_accuracy"] >= a["test_accuracy"]
                and b["two_qubit_gates"] <= a["two_qubit_gates"]
                and b["circuit_depth"] <= a["circuit_depth"]
            )
            strictly_better = (
                b["test_accuracy"] > a["test_accuracy"]
                or b["two_qubit_gates"] < a["two_qubit_gates"]
                or b["circuit_depth"] < a["circuit_depth"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        flags[a["model_name"]] = not dominated
    return flags


def make_comparison_figure(rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300, sharey=True)

    colors = {
        "Fixed Shallow VQC": "#1B4F72",
        "Fixed Standard VQC": "#5D6D7E",
        "Fixed Deep VQC": "#808B96",
        "Search-Selected VQC (arch_4169ee9360)": "#B03A2E",
    }
    markers = {
        "Fixed Shallow VQC": "o",
        "Fixed Standard VQC": "s",
        "Fixed Deep VQC": "^",
        "Search-Selected VQC (arch_4169ee9360)": "D",
    }

    # Panel A: Test Accuracy vs CX Gates
    ax = axes[0]
    for r in rows:
        name = r["model_name"]
        ax.scatter(
            r["two_qubit_gates"],
            r["test_accuracy"] * 100.0,
            s=115 if "Selected" in name or "Shallow" in name else 85,
            color=colors[name],
            marker=markers[name],
            edgecolors="#111111",
            linewidth=0.9,
            zorder=4,
        )

    # Frontier curve connecting non-dominated (Selected -> Shallow)
    nd = sorted([r for r in rows if r["pareto_non_dominated_acc_cx_depth"]], key=lambda x: x["two_qubit_gates"])
    if len(nd) >= 2:
        ax.plot(
            [r["two_qubit_gates"] for r in nd],
            [r["test_accuracy"] * 100.0 for r in nd],
            linestyle="--",
            color="#1B4F72",
            linewidth=1.1,
            alpha=0.65,
            zorder=2,
            label="Pareto tradeoff (Accuracy vs CX)",
        )

    # Careful non-overlapping annotations
    ann_cx = {
        "Fixed Shallow VQC": ((1.1, 0.0), "left", "center", "Shallow VQC\n(99.0%, 3 CX, d=6)"),
        "Fixed Standard VQC": ((1.0, 0.2), "left", "center", "Standard VQC\n(95.0%, 6 CX, d=12)"),
        "Fixed Deep VQC": ((-0.8, 0.6), "right", "bottom", "Deep VQC\n(92.0%, 16 CX, d=27)"),
        "Search-Selected VQC (arch_4169ee9360)": ((1.1, -0.5), "left", "center", "Selected QAS\n(90.0%, 1 CX, d=10)"),
    }
    for r in rows:
        name = r["model_name"]
        dx, dy = ann_cx[name][0]
        ax.annotate(
            ann_cx[name][3],
            xy=(r["two_qubit_gates"], r["test_accuracy"] * 100.0),
            xytext=(r["two_qubit_gates"] + dx, r["test_accuracy"] * 100.0 + dy),
            ha=ann_cx[name][1],
            va=ann_cx[name][2],
            fontsize=8.2,
            color=colors[name],
            fontweight="bold" if ("Selected" in name or "Shallow" in name) else "normal",
        )

    ax.set_xlabel("Two-Qubit Entangling Gates (CX Count)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Held-Out Test Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Accuracy vs. Two-Qubit CX Count", fontsize=10.2, fontweight="bold")
    ax.set_xlim(-0.5, 18.0)
    ax.set_ylim(87.5, 101.2)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Test Accuracy vs Circuit Depth
    ax = axes[1]
    for r in rows:
        name = r["model_name"]
        ax.scatter(
            r["circuit_depth"],
            r["test_accuracy"] * 100.0,
            s=115 if "Selected" in name or "Shallow" in name else 85,
            color=colors[name],
            marker=markers[name],
            edgecolors="#111111",
            linewidth=0.9,
            zorder=4,
        )

    ann_d = {
        "Fixed Shallow VQC": ((1.1, -0.1), "left", "center", "Shallow VQC\n(Shallowest & Most Accurate)"),
        "Fixed Standard VQC": ((1.1, 0.2), "left", "center", "Standard VQC\n(d=12, 34 gates)"),
        "Fixed Deep VQC": ((-0.9, 0.6), "right", "bottom", "Deep VQC\n(d=27, 60 gates)"),
        "Search-Selected VQC (arch_4169ee9360)": ((1.1, -0.3), "left", "center", "Selected QAS\n(1 CX, d=10, 37 gates)"),
    }
    for r in rows:
        name = r["model_name"]
        dx, dy = ann_d[name][0]
        ax.annotate(
            ann_d[name][3],
            xy=(r["circuit_depth"], r["test_accuracy"] * 100.0),
            xytext=(r["circuit_depth"] + dx, r["test_accuracy"] * 100.0 + dy),
            ha=ann_d[name][1],
            va=ann_d[name][2],
            fontsize=8.2,
            color=colors[name],
            fontweight="bold" if ("Selected" in name or "Shallow" in name) else "normal",
        )

    ax.set_xlabel("Logical Circuit Depth", fontsize=9.5, fontweight="bold")
    ax.set_title("(b) Accuracy vs. Circuit Depth", fontsize=10.2, fontweight="bold")
    ax.set_xlim(3.5, 29.5)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Accuracy–Complexity Tradeoff Across Fixed and Search-Selected VQCs (maxiter=35)",
        fontsize=11.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = np.load(PROJ_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    with open(PROJ_ROOT / "experiments" / "results" / "best_architecture.json", "r", encoding="utf-8") as f:
        best_arch = json.load(f)
    cfg = best_arch["config"]

    with open(PROJ_ROOT / "experiments" / "results" / "benchmark_comparison.json", "r", encoding="utf-8") as f:
        saved_bench = {r["model_name"]: r for r in json.load(f)["results"]}

    selected_vqc = ConfigurableVQC(
        num_qubits=int(cfg["num_qubits"]),
        num_layers=int(cfg["num_layers"]),
        rotation_gates=list(cfg["rotation_gates"]),
        entanglement_type=str(cfg["entanglement_type"]),
        entanglement_freq=int(cfg.get("entanglement_freq", 1)),
        maxiter=35,
        random_seed=42,
    )

    models = [
        ("Fixed Shallow VQC", create_fixed_shallow_vqc(maxiter=35, random_seed=42)),
        ("Fixed Standard VQC", create_fixed_standard_vqc(maxiter=35, random_seed=42)),
        ("Fixed Deep VQC", create_fixed_deep_vqc(maxiter=35, random_seed=42)),
        ("Search-Selected VQC (arch_4169ee9360)", selected_vqc),
    ]

    fit_calc = FitnessCalculator(w_performance=0.5, w_complexity=0.3, w_robustness=0.2)
    noise_cfg = NoiseModelConfig(name="Medium_Noise", single_qubit_error=0.001, two_qubit_error=0.01, measurement_error=0.015, shots=1024)
    seed_eval = SeedManager(42).derive_seed("vqc_evaluator")

    rows: list[dict[str, Any]] = []
    for name, vqc in models:
        vqc.fit(X_train, y_train)
        val_rep = vqc.evaluate(X_val, y_val)
        test_rep = vqc.evaluate(X_test, y_test)

        # Also evaluate validation fitness F(A) under Medium Noise for uniform comparison
        noise_eval = NoiseEvaluator(seed=seed_eval)
        noise_val_rep = noise_eval.evaluate(vqc=vqc, X_test=X_val, y_test=y_val, noise_config=noise_cfg)
        fb = fit_calc.evaluate(val_accuracy=val_rep.accuracy, metadata=vqc.metadata, noisy_accuracy=noise_val_rep.noisy_metrics.accuracy)

        # Cross-check against saved EXP-BENCH-20261120
        saved_key = "Optimized VQC (arch_4169ee9360)" if "Selected" in name else name
        saved = saved_bench[saved_key]

        meta = vqc.metadata
        rows.append(
            {
                "model_name": name,
                "num_parameters": meta.num_trainable_parameters,
                "circuit_depth": meta.circuit_depth,
                "total_gates": meta.total_gates,
                "single_qubit_gates": meta.single_qubit_gates,
                "two_qubit_gates": meta.two_qubit_gates,
                "val_accuracy": round(val_rep.accuracy, 4),
                "test_accuracy": round(test_rep.accuracy, 4),
                "test_f1": round(test_rep.f1_macro, 4),
                "noisy_val_accuracy_med": round(noise_val_rep.noisy_metrics.accuracy, 4),
                "complexity_score_C": round(fb.complexity_score, 4),
                "robustness_score_R": round(fb.robustness_score, 4),
                "val_fitness_F": round(fb.scalar_fitness, 4),
                "matches_saved_bench_test_acc": round(test_rep.accuracy, 4) == saved["test_accuracy"],
                "matches_saved_bench_val_acc": round(val_rep.accuracy, 4) == saved["val_accuracy"],
                "matches_saved_bench_cx": meta.two_qubit_gates == saved["two_qubit_gates"],
                "matches_saved_bench_depth": meta.circuit_depth == saved["circuit_depth"],
            }
        )

    nd_flags = pareto_non_dominated(rows)
    for r in rows:
        r["pareto_non_dominated_acc_cx_depth"] = nd_flags[r["model_name"]]

    out_dir = PROJ_ROOT / "experiments" / "additional_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "accuracy_vs_complexity_results.json"
    out_fig = out_dir / "fig_accuracy_vs_complexity.png"

    payload = {
        "experiment_id": "EXP-FOLLOWUP-ACC-VS-COMPLEXITY",
        "protocol": "Standardized maxiter=35, random_seed=42, Fashion-MNIST 0 vs 9 (200/60/100)",
        "models": rows,
        "key_findings": {
            "most_accurate_model": max(rows, key=lambda r: r["test_accuracy"])["model_name"],
            "shallowest_model": min(rows, key=lambda r: r["circuit_depth"])["model_name"],
            "fewest_total_gates_model": min(rows, key=lambda r: r["total_gates"])["model_name"],
            "fewest_cx_gates_model": min(rows, key=lambda r: r["two_qubit_gates"])["model_name"],
            "lowest_combined_C_model": min(rows, key=lambda r: r["complexity_score_C"])["model_name"],
            "pareto_frontier_acc_cx_depth": [r["model_name"] for r in rows if r["pareto_non_dominated_acc_cx_depth"]],
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_comparison_figure(rows, out_fig)

    print("=" * 112)
    print(f"{'Model':<38} | {'Acc(Test)':>9} | {'Acc(Val)':>8} | {'CX':>3} | {'Depth':>5} | {'Gates':>5} | {'Params':>6} | {'C(A)':>6} | {'F(A)':>6} | {'ParetoND'}")
    print("=" * 112)
    for r in rows:
        print(
            f"{r['model_name']:<38} | {r['test_accuracy']*100:8.2f}% | {r['val_accuracy']*100:7.2f}% | "
            f"{r['two_qubit_gates']:>3} | {r['circuit_depth']:>5} | {r['total_gates']:>5} | "
            f"{r['num_parameters']:>6} | {r['complexity_score_C']:>6.4f} | {r['val_fitness_F']:>6.4f} | "
            f"{r['pareto_non_dominated_acc_cx_depth']}"
        )
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved Figure: {out_fig}")


if __name__ == "__main__":
    main()
