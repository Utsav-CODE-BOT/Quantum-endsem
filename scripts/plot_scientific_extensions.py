"""Plot Phase 7 scientific extensions summary figures from scientific_extensions.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res_path = root / "experiments" / "results" / "improvements" / "scientific_extensions.json"
    fig_dir = root / "experiments" / "figures" / "improvements"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    # 3-panel publication figure:
    # (a) Extension B: COBYLA maxiter sensitivity (test accuracy %)
    # (b) Extension D: Logical vs Transpiled CX counts (Linear_4Q & HeavyHex_4Q)
    # (c) Extension E: Class 0 vs 9 vs Harder Class 0 vs 6 (Test accuracy %)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=300)

    # Panel (a): Extension B
    ax = axes[0]
    b_rows = data["extension_B_training_budget_sensitivity"]["results"]
    models = [
        ("Fixed Shallow VQC", "Shallow VQC (8p)", "#1B4F72", "o"),
        ("Fixed Standard VQC", "Standard VQC (24p)", "#2874A6", "s"),
        ("Fixed Deep VQC", "Deep VQC (40p)", "#117864", "^"),
        ("Search-Selected VQC (arch_4169ee9360)", "Selected arch (32p)", "#B03A2E", "*"),
    ]
    budgets = [25, 35, 75]
    for m_key, m_lbl, col, mk in models:
        ys = [
            next(r["test_accuracy"] * 100.0 for r in b_rows if r["model_name"] == m_key and r["maxiter"] == b)
            for b in budgets
        ]
        ax.plot(budgets, ys, marker=mk, markersize=8 if mk == "*" else 6, linewidth=1.8, color=col, label=m_lbl)
    ax.set_xticks(budgets)
    ax.set_xlabel("COBYLA Max Iterations")
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_ylim(80, 102)
    ax.set_title("(a) Optimizer Budget Sensitivity")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)

    # Panel (b): Extension D
    ax = axes[1]
    d_rows = data["extension_D_hardware_transpilation"]["results"]
    d_models = [
        ("Fixed Shallow VQC", "Shallow"),
        ("Fixed Standard VQC", "Standard"),
        ("Fixed Deep VQC", "Deep"),
        ("Search-Selected VQC (arch_4169ee9360)", "Selected\n(arch_4169)"),
    ]
    x = np.arange(len(d_models))
    w = 0.25
    log_cx = [next(r["logical_cx"] for r in d_rows if r["model_name"] == m and r["coupling_map"] == "Linear_4Q") for m, _ in d_models]
    lin_cx = [next(r["transpiled_cx"] for r in d_rows if r["model_name"] == m and r["coupling_map"] == "Linear_4Q") for m, _ in d_models]
    hhx_cx = [next(r["transpiled_cx"] for r in d_rows if r["model_name"] == m and r["coupling_map"] == "T_HeavyHex_4Q_Subgraph") for m, _ in d_models]
    b1 = ax.bar(x - w, log_cx, width=w, color="#85929E", label="Logical CX")
    b2 = ax.bar(x, lin_cx, width=w, color="#2E86C1", label="Linear 4Q CX")
    b3 = ax.bar(x + w, hhx_cx, width=w, color="#B03A2E", label="Heavy-Hex CX")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{int(h)}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in d_models], fontsize=8)
    ax.set_ylabel("Two-Qubit CX Count")
    ax.set_ylim(0, 68)
    ax.set_title("(b) Transpiled CX Routing Overhead")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)

    # Panel (c): Extension E (Harder Class Pair 0 vs 6)
    ax = axes[2]
    e_base = data["extension_E_harder_class_pair"]["baseline_comparisons"]
    e_srch = data["extension_E_harder_class_pair"]["search_comparison_seed42"]
    e_labels = ["Linear\nSVM", "RBF\nSVM", "Tuned\nMLP(16)", "Shallow\nVQC", "Std\nVQC", "EA\nWinner", "RS\nWinner"]
    e_vals = [
        next(r["test_accuracy"] * 100.0 for r in e_base if r["model_name"] == "Linear SVM"),
        next(r["test_accuracy"] * 100.0 for r in e_base if r["model_name"] == "RBF SVM"),
        next(r["test_accuracy"] * 100.0 for r in e_base if r["model_name"] == "Tuned MLP (16,) iter=1000"),
        next(r["test_accuracy"] * 100.0 for r in e_base if r["model_name"] == "Fixed Shallow VQC"),
        next(r["test_accuracy"] * 100.0 for r in e_base if r["model_name"] == "Fixed Standard VQC"),
        next(r["retrained_test_acc_maxiter35"] * 100.0 for r in e_srch if r["method"] == "EA_0vs6_Winner"),
        next(r["retrained_test_acc_maxiter35"] * 100.0 for r in e_srch if r["method"] == "RS_0vs6_Winner"),
    ]
    e_colors = ["#5D6D7E", "#5D6D7E", "#1F618D", "#2874A6", "#2874A6", "#B03A2E", "#117864"]
    x2 = np.arange(len(e_labels))
    bars = ax.bar(x2, e_vals, width=0.62, color=e_colors)
    for bar, v in zip(bars, e_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(e_labels, fontsize=7.5)
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_ylim(55, 92)
    ax.set_title("(c) Harder Pair: Class 0 vs. Class 6")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("Phase 7 Controlled Scientific Extensions (B, D, E)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_fig = fig_dir / "scientific_extensions.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
