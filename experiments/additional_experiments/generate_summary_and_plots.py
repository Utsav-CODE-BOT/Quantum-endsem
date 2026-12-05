"""Summarize validated findings from all 3 standalone experiments and plot MLP diagnostic figure."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent


def main() -> None:
    with open(BASE / "random_vs_evolutionary_results.json", "r", encoding="utf-8") as f:
        re_data = json.load(f)

    print("=== PER-SEED RANDOM VS EVOLUTIONARY ===")
    for r in re_data["per_seed"]:
        s = r["seed"]
        ea = r["evolutionary_search"]
        eab = ea["at_budget_9"]
        rsb = r["random_search"]["best"]
        print(
            f"Seed {s:4d} | EA@9: {eab['arch_id']} L={eab['config']['num_layers']} "
            f"rot={eab['config']['rotation_gates']} ent={eab['config']['entanglement_type']} "
            f"F={eab['fitness']:.4f} val={eab['val_accuracy']*100:.2f}% noisy={eab['noisy_val_accuracy']*100:.2f}% "
            f"test={eab['test_accuracy']*100:.1f}% CX={eab['two_qubit_gates']} d={eab['circuit_depth']} "
            f"eval_idx={eab['unique_eval_idx']} gen={ea['winner_discovered_in_generation']} "
            f"t9={ea['runtime_to_9_unique_seconds']}s tFull={ea['total_runtime_seconds']}s uFull={ea['unique_architectures_evaluated']}"
        )
        print(
            f"          | RS@9: {rsb['arch_id']} L={rsb['config']['num_layers']} "
            f"rot={rsb['config']['rotation_gates']} ent={rsb['config']['entanglement_type']} "
            f"F={rsb['fitness']:.4f} val={rsb['val_accuracy']*100:.2f}% noisy={rsb['noisy_val_accuracy']*100:.2f}% "
            f"test={rsb['test_accuracy']*100:.1f}% CX={rsb['two_qubit_gates']} d={rsb['circuit_depth']} "
            f"eval_idx={rsb['unique_eval_idx']} t={r['random_search']['total_runtime_seconds']}s"
        )

    with open(BASE / "mlp_investigation_results.json", "r", encoding="utf-8") as f:
        mlp = json.load(f)

    print("\n=== SEED 42 MLP LOSS & CONVERGENCE TRACE ACROSS CONFIGS ===")
    for k, block in mlp["configs"].items():
        r42 = block["per_seed"][0]
        assert r42["seed"] == 42
        print(
            f"Seed 42 {k:<38} | n_iter={r42['n_iter']:4d} conv={str(r42['converged']):<5} "
            f"loss={r42['final_loss']:.4f} deadTr={r42['dead_hidden_units_train']} "
            f"tr={r42['train_accuracy']*100:5.1f}% val={r42['val_accuracy']*100:5.1f}% test={r42['test_accuracy']*100:5.1f}%"
        )

    selected = [
        ("ReLU (4) iter=300\n[Repo Baseline]", "baseline_relu_h4_adam_lr0.001_iter300"),
        ("ReLU (4)\niter=1000", "relu_h4_adam_lr0.001_iter1000"),
        ("ReLU (4)\niter=3000", "relu_h4_adam_lr0.001_iter3000"),
        ("ReLU (4)\nlr=0.01, 1k", "relu_h4_adam_lr0.01_iter1000"),
        ("ReLU (4)\nL-BFGS", "relu_h4_lbfgs_iter1000"),
        ("Tanh (4)\niter=2000", "tanh_h4_adam_lr0.001_iter2000"),
        ("ReLU (4)+StdScale\niter=2000", "relu_h4_scaled_adam_lr0.001_iter2000"),
        ("ReLU (8)\niter=2000", "relu_h8_adam_lr0.001_iter2000"),
    ]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    b42 = mlp["configs"]["baseline_relu_h4_adam_lr0.001_iter300"]["per_seed"][0]
    r3k = mlp["configs"]["relu_h4_adam_lr0.001_iter3000"]["per_seed"][0]
    s42 = mlp["configs"]["relu_h4_scaled_adam_lr0.001_iter2000"]["per_seed"][0]
    t42 = mlp["configs"]["tanh_h4_adam_lr0.001_iter2000"]["per_seed"][0]

    for lbl, run, col, ls in [
        (f"Repo ReLU (4) iter=300 (loss={b42['final_loss']:.3f}, test={b42['test_accuracy']*100:.0f}%)", b42, "#B03A2E", "-"),
        (f"ReLU (4) iter=3000 (loss={r3k['final_loss']:.3f}, test={r3k['test_accuracy']*100:.0f}%)", r3k, "#D68910", ":"),
        (f"Tanh (4) iter=2000 (loss={t42['final_loss']:.3f}, test={t42['test_accuracy']*100:.0f}%)", t42, "#2874A6", "--"),
        (f"ReLU (4)+StdScale (loss={s42['final_loss']:.3f}, test={s42['test_accuracy']*100:.0f}%)", s42, "#1E8449", "-."),
    ]:
        lc = run["loss_curve_sample"]
        xp = np.linspace(0, run["n_iter"], len(lc))
        ax.plot(xp, lc, label=lbl, color=col, linestyle=ls, linewidth=1.8)
    ax.axhline(np.log(2), color="#555555", linestyle=":", linewidth=1.0, label="ln(2)=0.693 (chance loss)")
    ax.set_xlabel("Adam Iteration Step", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Training Loss", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Seed 42 Convergence (All 25 Parameters)", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.0, loc="upper right", frameon=True)

    ax2 = axes[1]
    labels = [lbl for lbl, _ in selected]
    means = [mlp["configs"][k]["summary"]["test_acc_mean_std_min_max"][0] * 100 for _, k in selected]
    stds = [mlp["configs"][k]["summary"]["test_acc_mean_std_min_max"][1] * 100 for _, k in selected]
    mins = [mlp["configs"][k]["summary"]["test_acc_mean_std_min_max"][2] * 100 for _, k in selected]
    y = np.arange(len(labels))
    cols = ["#B03A2E"] + ["#5D6D7E"] * 4 + ["#2874A6", "#1E8449", "#34495E"]
    ax2.barh(y, means, xerr=stds, capsize=3, height=0.62, color=cols, alpha=0.88, edgecolor="#222222")
    for i, (m, sd, mn) in enumerate(zip(means, stds, mins)):
        ax2.text(m + sd + 2.2, i, f"{m:.1f}% ± {sd:.1f}% (min {mn:.0f}%)", va="center", ha="left", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 156)
    ax2.set_xlabel("Held-Out Test Accuracy Across 10 Seeds (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) 10-Seed Accuracy Stability by Config & Budget", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Diagnostic Investigation of Classical MLP 40% Baseline (Fashion-MNIST 4-PCA Task)",
        fontsize=10.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_fig = BASE / "fig_mlp_investigation.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
