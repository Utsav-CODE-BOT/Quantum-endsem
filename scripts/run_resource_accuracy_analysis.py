"""Phase 5: Resource-Accuracy Tradeoff & Non-Dominated Dominance Analysis.

Analyzes both:
1. Predefined standardized models from EXP-BENCH-20261120 (benchmark_comparison.json)
   for Test Accuracy vs. CX Gates, Depth, and Normalized Complexity C(A).
2. All 9 evaluated search candidates from EXP-SEARCH-4169EE9360 (and multi-seed pool if available)
   strictly using Validation Accuracy vs. CX Gates, Depth, and Normalized Complexity C(A).

Writes outputs under experiments/results/improvements/ and experiments/figures/improvements/.
Does NOT mutate historical files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

from src.evaluation.fitness import FitnessCalculator
from src.quantum.circuit_generator import CircuitMetadata
from src.utils.experiment_id import generate_experiment_id


def non_dominated_2d(items: list[dict[str, Any]], acc_key: str, cost_key: str) -> set[str]:
    """Return IDs/names that are Pareto non-dominated for maximizing acc_key and minimizing cost_key."""
    nd: set[str] = set()
    for a in items:
        dominated = False
        for b in items:
            if b["label"] == a["label"]:
                continue
            no_worse = b[acc_key] >= a[acc_key] and b[cost_key] <= a[cost_key]
            strictly_better = b[acc_key] > a[acc_key] or b[cost_key] < a[cost_key]
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            nd.add(a["label"])
    return nd


def non_dominated_3d(items: list[dict[str, Any]], acc_key: str, c1: str, c2: str) -> set[str]:
    """Non-dominated for maximizing acc_key while minimizing both c1 and c2."""
    nd: set[str] = set()
    for a in items:
        dominated = False
        for b in items:
            if b["label"] == a["label"]:
                continue
            no_worse = b[acc_key] >= a[acc_key] and b[c1] <= a[c1] and b[c2] <= a[c2]
            strictly_better = b[acc_key] > a[acc_key] or b[c1] < a[c1] or b[c2] < a[c2]
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            nd.add(a["label"])
    return nd


def plot_standardized_tradeoffs(rows: list[dict[str, Any]], fig_dir: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    colors = {
        "Fixed Shallow VQC": "#1B4F72",
        "Fixed Standard VQC": "#5D6D7E",
        "Fixed Deep VQC": "#808B96",
        "Optimized VQC (arch_4169ee9360)": "#B03A2E",
    }
    markers = {
        "Fixed Shallow VQC": "o",
        "Fixed Standard VQC": "s",
        "Fixed Deep VQC": "^",
        "Optimized VQC (arch_4169ee9360)": "D",
    }
    short = {
        "Fixed Shallow VQC": "Shallow VQC",
        "Fixed Standard VQC": "Standard VQC",
        "Fixed Deep VQC": "Deep VQC",
        "Optimized VQC (arch_4169ee9360)": "Selected QAS",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=300, sharey=True)
    panels = [
        ("two_qubit_gates", "Two-Qubit CX Gates", "(a) Test Acc vs. CX Count", "nd_cx", (-0.5, 18.2)),
        ("circuit_depth", "Logical Circuit Depth", "(b) Test Acc vs. Circuit Depth", "nd_depth", (3.5, 29.8)),
        ("complexity_score", "Normalized Complexity C(A)", "(c) Test Acc vs. Complexity C(A)", "nd_complexity", (0.04, 0.59)),
    ]

    for ax, (xkey, xlabel, title, nd_key, xlim) in zip(axes, panels):
        nd_pts = sorted([r for r in rows if r[nd_key]], key=lambda z: z[xkey])
        if len(nd_pts) >= 2:
            ax.plot(
                [p[xkey] for p in nd_pts],
                [p["test_accuracy"] * 100.0 for p in nd_pts],
                linestyle="--",
                color="#1B4F72",
                linewidth=1.1,
                alpha=0.65,
                label="Observed non-dominated (evaluated set)",
            )
        for r in rows:
            name = r["label"]
            is_nd = r[nd_key]
            ax.scatter(
                r[xkey],
                r["test_accuracy"] * 100.0,
                s=115 if is_nd else 85,
                color=colors[name],
                marker=markers[name],
                edgecolors="#111111",
                linewidth=1.0 if is_nd else 0.7,
                zorder=4,
            )
            tag = " [ND]" if is_nd else ""
            dx = (xlim[1] - xlim[0]) * 0.04
            dy = -0.35 if "Optimized" in name else (0.25 if "Deep" not in name else 0.55)
            ha = "left"
            if xkey != "two_qubit_gates" and "Deep" in name:
                dx = -dx
                ha = "right"
            elif xkey == "two_qubit_gates" and "Deep" in name:
                dx = -dx
                ha = "right"
            ax.annotate(
                f"{short[name]}{tag}\n({r['test_accuracy']*100:.0f}%, x={r[xkey]:.2g})" if xkey == "complexity_score" else f"{short[name]}{tag}\n({r['test_accuracy']*100:.0f}%, {int(r[xkey])})",
                xy=(r[xkey], r["test_accuracy"] * 100.0),
                xytext=(r[xkey] + dx, r["test_accuracy"] * 100.0 + dy),
                ha=ha,
                va="center",
                fontsize=7.6,
                color=colors[name],
                fontweight="bold" if is_nd else "normal",
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(87.5, 101.5)
        ax.set_xlabel(xlabel, fontsize=9.2, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Standardized Held-Out Test Accuracy (%)", fontsize=9.2, fontweight="bold")
    fig.suptitle("Standardized VQC Resource–Accuracy Dominance Audit (EXP-BENCH-20261120)", fontsize=10.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "resource_accuracy_standardized.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_search_validation_tradeoffs(cands: list[dict[str, Any]], fig_dir: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300, sharey=True)

    custom_offsets = {
        "arch_21db4e0554": (16, 4),
        "arch_a1d9c24c2f": (18, -10),
        "arch_7055e3ef89": (-4, -46),
        "arch_68e36ef298": (10, -4),
        "arch_4169ee9360": (14, -14),
    }
    for ax, xkey, xlabel, title, nd_flag in [
        (axes[0], "two_qubit_gates", "Two-Qubit CX Gates", "(a) Validation Acc vs. CX Count (Search Candidates)", "nd_cx"),
        (axes[1], "complexity_score", "Normalized Complexity C(A)", "(b) Validation Acc vs. Normalized Complexity", "nd_complexity"),
    ]:
        for c in cands:
            is_sel = c["label"] == "arch_4169ee9360"
            is_nd = c[nd_flag]
            ax.scatter(
                c[xkey],
                c["val_accuracy"] * 100.0,
                s=130 if is_sel else (95 if is_nd else 60),
                color="#B03A2E" if is_sel else ("#1B4F72" if is_nd else "#95A5A6"),
                marker="*" if is_sel else ("o" if is_nd else "x"),
                alpha=1.0 if (is_sel or is_nd) else 0.65,
                zorder=5 if is_sel else (4 if is_nd else 2),
            )
            if is_sel or is_nd:
                ox, oy = custom_offsets.get(c["label"], (8, -6))
                ax.annotate(
                    f"{c['label']} ({c['val_accuracy']*100:.1f}%)",
                    xy=(c[xkey], c["val_accuracy"] * 100.0),
                    textcoords="offset points",
                    xytext=(ox, oy),
                    fontsize=7.1,
                    color="#B03A2E" if is_sel else "#1B4F72",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, alpha=0.6),
                )
        ax.set_ylim(22.0, 108.0)
        ax.set_xlabel(xlabel, fontsize=9.2, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Validation Accuracy (%)", fontsize=9.2, fontweight="bold")
    fig.suptitle("Evaluated Multi-Seed Search Candidate Space (Validation Objective Only)", fontsize=10.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "resource_accuracy_validation_candidates.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    bench_path = PROJ_ROOT / "experiments" / "results" / "benchmark_comparison.json"
    with open(bench_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    fit_calc = FitnessCalculator(w_performance=0.5, w_complexity=0.3, w_robustness=0.2)
    vqc_rows: list[dict[str, Any]] = []
    for r in bench_data["results"]:
        if r.get("circuit_depth") is None:
            continue
        meta = CircuitMetadata(
            4,
            int(r["circuit_depth"]),
            int(r["total_gates"]),
            int(r["total_gates"]) - int(r["two_qubit_gates"]),
            int(r["two_qubit_gates"]),
            {},
            4,
            int(r["num_parameters"]),
        )
        c_val = fit_calc.calculate_complexity(meta)
        vqc_rows.append(
            {
                "label": r["model_name"],
                "val_accuracy": float(r["val_accuracy"]),
                "test_accuracy": float(r["test_accuracy"]),
                "circuit_depth": int(r["circuit_depth"]),
                "two_qubit_gates": int(r["two_qubit_gates"]),
                "total_gates": int(r["total_gates"]),
                "num_parameters": int(r["num_parameters"]),
                "complexity_score": round(c_val, 6),
            }
        )

    nd_cx_test = non_dominated_2d(vqc_rows, "test_accuracy", "two_qubit_gates")
    nd_depth_test = non_dominated_2d(vqc_rows, "test_accuracy", "circuit_depth")
    nd_comp_test = non_dominated_2d(vqc_rows, "test_accuracy", "complexity_score")
    nd_3d_test = non_dominated_3d(vqc_rows, "test_accuracy", "two_qubit_gates", "circuit_depth")

    nd_cx_val = non_dominated_2d(vqc_rows, "val_accuracy", "two_qubit_gates")
    nd_depth_val = non_dominated_2d(vqc_rows, "val_accuracy", "circuit_depth")
    nd_comp_val = non_dominated_2d(vqc_rows, "val_accuracy", "complexity_score")

    for r in vqc_rows:
        lbl = r["label"]
        r["nd_cx"] = lbl in nd_cx_test
        r["nd_depth"] = lbl in nd_depth_test
        r["nd_complexity"] = lbl in nd_comp_test
        r["nd_3d_acc_cx_depth"] = lbl in nd_3d_test
        r["val_nd_cx"] = lbl in nd_cx_val
        r["val_nd_depth"] = lbl in nd_depth_val
        r["val_nd_complexity"] = lbl in nd_comp_val

    # Deduplicated candidate metrics across available multi-seed search logs (or EXP-SEARCH-4169EE9360 if Phase 4 hasn't finished)
    ea_multi_path = PROJ_ROOT / "experiments" / "results" / "improvements" / "evolutionary_search_multiseed.json"
    rs_multi_path = PROJ_ROOT / "experiments" / "results" / "improvements" / "random_search_results.json"
    cand_map: dict[str, dict[str, Any]] = {}
    for p in (ea_multi_path, rs_multi_path):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                runs = json.load(f).get("runs", [])
            for run in runs:
                for item in run.get("unique_trace", []):
                    aid = item["arch_id"]
                    if item.get("success") and aid not in cand_map:
                        cand_map[aid] = {
                            "label": aid,
                            "val_accuracy": float(item["val_accuracy"]),
                            "circuit_depth": int(item["circuit_depth"]),
                            "two_qubit_gates": int(item["two_qubit_gates"]),
                            "complexity_score": float(item["complexity_score"]),
                            "fitness": float(item["fitness"]),
                        }
    cand_list = list(cand_map.values())
    if cand_list:
        c_nd_cx = non_dominated_2d(cand_list, "val_accuracy", "two_qubit_gates")
        c_nd_comp = non_dominated_2d(cand_list, "val_accuracy", "complexity_score")
        for c in cand_list:
            c["nd_cx"] = c["label"] in c_nd_cx
            c["nd_complexity"] = c["label"] in c_nd_comp

    out_dir = PROJ_ROOT / "experiments" / "results" / "improvements"
    fig_dir = PROJ_ROOT / "experiments" / "figures" / "improvements"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_standardized_tradeoffs(vqc_rows, fig_dir)
    if cand_list:
        plot_search_validation_tradeoffs(cand_list, fig_dir)

    out_payload = {
        "experiment_id": generate_experiment_id("RES-ACC"),
        "standardized_models": vqc_rows,
        "observed_non_dominated_standardized": {
            "test_acc_vs_cx": sorted(nd_cx_test),
            "test_acc_vs_depth": sorted(nd_depth_test),
            "test_acc_vs_complexity": sorted(nd_comp_test),
            "test_acc_vs_cx_and_depth_3d": sorted(nd_3d_test),
        },
        "observed_non_dominated_validation_pool": {
            "pool_size": len(cand_list),
            "val_acc_vs_cx": sorted(c_nd_cx) if cand_list else [],
            "val_acc_vs_complexity": sorted(c_nd_comp) if cand_list else [],
        },
    }
    with open(out_dir / "resource_accuracy_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print("Saved resource_accuracy_analysis.json and plots successfully.")


if __name__ == "__main__":
    main()
