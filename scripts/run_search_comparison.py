"""Phase 4: Paired 5-Seed Comparison of Random Search vs. Evolutionary Search.

Uses:
- src.optimization.random_search.RandomSearchEngine (budget = 9 unique evaluations)
- src.optimization.evolutionary_search.EvolutionarySearchEngine (pop_size=6, max_generations=3, elite_count=2)
- Identical ArchitectureSpace, ArchitectureEvaluator (COBYLA maxiter=25, Medium_Noise 1,024 shots),
  and FitnessCalculator (0.50*Acc - 0.30*Comp + 0.20*Rob).

Seeds: [42, 123, 2024, 2025, 2026]. Saves results incrementally to experiments/results/improvements/.
Does NOT overwrite experiments/results/search_history.json or best_architecture.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.evaluator import ArchitectureEvaluator, CandidateEvaluationResult
from src.evaluation.fitness import FitnessCalculator
from src.optimization.architecture_space import ArchitectureSpace
from src.optimization.evolutionary_search import EvolutionarySearchEngine
from src.optimization.random_search import RandomSearchEngine
from src.quantum.architecture_schema import ArchitectureConfig
from src.quantum.vqc_model import ConfigurableVQC
from src.utils.experiment_id import generate_experiment_id
from src.utils.seed_manager import SeedManager


class ChronologicalEvaluator(ArchitectureEvaluator):
    """Wraps ArchitectureEvaluator to trace unique chronological evaluations and runtime without cross-method leakage."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.unique_trace: list[dict[str, Any]] = []
        self.t_init = time.perf_counter()

    def evaluate(self, config: ArchitectureConfig) -> CandidateEvaluationResult:
        res = super().evaluate(config)
        if not res.is_cached:
            self.unique_trace.append(
                {
                    "unique_eval_idx": len(self.unique_trace) + 1,
                    "arch_id": res.arch_id,
                    "config": res.config.to_dict(),
                    "success": bool(res.success),
                    "fitness": round(float(res.fitness), 6),
                    "val_accuracy": round(float(res.val_metrics.accuracy), 4),
                    "noisy_val_accuracy": (
                        round(float(res.noisy_val_metrics.accuracy), 4)
                        if res.noisy_val_metrics is not None
                        else None
                    ),
                    "complexity_score": (
                        round(float(res.fitness_breakdown.complexity_score), 6)
                        if res.fitness_breakdown is not None
                        else None
                    ),
                    "robustness_score": (
                        round(float(res.fitness_breakdown.robustness_score), 6)
                        if res.fitness_breakdown is not None
                        else None
                    ),
                    "circuit_depth": int(res.circuit_metadata.circuit_depth),
                    "two_qubit_gates": int(res.circuit_metadata.two_qubit_gates),
                    "total_gates": int(res.circuit_metadata.total_gates),
                    "num_parameters": int(res.circuit_metadata.num_trainable_parameters),
                    "training_time_seconds": float(res.training_time_seconds),
                    "elapsed_wall_seconds": round(time.perf_counter() - self.t_init, 2),
                }
            )
        return res


def predefined_test_eval(
    cfg_dict: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    maxiter: int,
    seed: int,
) -> dict[str, Any]:
    vqc = ConfigurableVQC(
        num_qubits=int(cfg_dict["num_qubits"]),
        num_layers=int(cfg_dict["num_layers"]),
        rotation_gates=list(cfg_dict["rotation_gates"]),
        entanglement_type=str(cfg_dict["entanglement_type"]),
        entanglement_freq=int(cfg_dict.get("entanglement_freq", 1)),
        feature_rotation=str(cfg_dict.get("feature_rotation", "ry")),
        measurement_strategy=str(cfg_dict.get("measurement_strategy", "parity")),
        maxiter=maxiter,
        random_seed=seed,
    )
    vqc.fit(X_train, y_train)
    preds = vqc.predict(X_test)
    probs = vqc.predict_proba(X_test)
    rep = compute_classification_metrics(y_test, preds, probs)
    return {
        "test_accuracy": round(float(rep.accuracy), 4),
        "test_f1": round(float(rep.f1_macro), 4),
    }


def make_comparison_plots(ea_runs: list[dict[str, Any]], rs_runs: list[dict[str, Any]], fig_dir: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. search_comparison.png: (a) Best fitness vs unique evaluations; (b) Selected Validation Acc vs CX count
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)

    ax = axes[0]
    budget = 9
    eval_axis = np.arange(1, budget + 1)

    def build_curves(runs: list[dict[str, Any]]) -> np.ndarray:
        mats = []
        for r in runs:
            best = -999.0
            curve = []
            tr = r["unique_trace"][:budget]
            while len(tr) < budget:
                tr.append(tr[-1])
            for item in tr:
                if item["success"]:
                    best = max(best, item["fitness"])
                curve.append(best)
            mats.append(curve)
        return np.array(mats, dtype=float)

    rs_mat = build_curves(rs_runs)
    ea_mat = build_curves(ea_runs)
    rs_mean, rs_sd = rs_mat.mean(axis=0), rs_mat.std(axis=0, ddof=1) if len(rs_runs) > 1 else np.zeros(budget)
    ea_mean, ea_sd = ea_mat.mean(axis=0), ea_mat.std(axis=0, ddof=1) if len(ea_runs) > 1 else np.zeros(budget)

    ax.plot(eval_axis, rs_mean, marker="s", linestyle="--", color="#616A6B", linewidth=1.9, label="Random Search (mean ± sd)")
    ax.fill_between(eval_axis, rs_mean - rs_sd, rs_mean + rs_sd, color="#616A6B", alpha=0.14)
    ax.plot(eval_axis, ea_mean, marker="o", linestyle="-", color="#1B4F72", linewidth=2.0, label="Evolutionary Search (mean ± sd)")
    ax.fill_between(eval_axis, ea_mean - ea_sd, ea_mean + ea_sd, color="#1B4F72", alpha=0.14)
    ax.axvline(6.5, color="#B03A2E", linestyle=":", linewidth=1.1)
    ax.text(6.6, min(rs_mean.min(), ea_mean.min()), "Gen 1 ends (6 random)\nEA operators begin →", fontsize=7.5, color="#B03A2E", va="bottom")
    ax.set_xticks(eval_axis)
    ax.set_xlabel("Unique Candidate Evaluations", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Best Validation Fitness F(A)", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Anytime Convergence Across 5 Seeds (Budget = 9)", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)

    # Panel (b): Validation Accuracy vs CX Gates for selected winners across all 5 seeds
    ax2 = axes[1]
    rs_offsets = {42: (-18, 8), 123: (-24, -10), 2024: (-26, 8), 2025: (-22, 6), 2026: (-22, 6)}
    ea_offsets = {42: (7, -6), 123: (7, 4), 2024: (6, -12), 2025: (6, -12), 2026: (7, -8)}
    for r in rs_runs:
        b = r["best_at_budget_9"]
        s = r["seed"]
        ax2.scatter(b["two_qubit_gates"] - 0.08, b["val_accuracy"] * 100.0, color="#616A6B", marker="s", s=85, edgecolors="#111111", zorder=3)
        ox, oy = rs_offsets.get(s, (-14, 6))
        ax2.annotate(f"RS-{s}", (b["two_qubit_gates"] - 0.08, b["val_accuracy"] * 100.0), textcoords="offset points", xytext=(ox, oy), fontsize=7.1, color="#424949", fontweight="bold")
    for r in ea_runs:
        b = r["best_at_budget_9"]
        s = r["seed"]
        ax2.scatter(b["two_qubit_gates"] + 0.08, b["val_accuracy"] * 100.0, color="#1B4F72", marker="o", s=85, edgecolors="#111111", zorder=4)
        ox, oy = ea_offsets.get(s, (5, -9))
        ax2.annotate(f"EA-{s}", (b["two_qubit_gates"] + 0.08, b["val_accuracy"] * 100.0), textcoords="offset points", xytext=(ox, oy), fontsize=7.1, color="#1B4F72", fontweight="bold")
    ax2.scatter([], [], color="#616A6B", marker="s", s=85, label="Random Search Winners")
    ax2.scatter([], [], color="#1B4F72", marker="o", s=85, label="Evolutionary Winners")
    ax2.set_xlabel("Two-Qubit CX Gates of Selected Candidate", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Validation Accuracy (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Selected Architectures: Val Accuracy vs. CX Count", fontsize=10.0, fontweight="bold", pad=10)
    ax2.set_xlim(-0.9, max([r["best_at_budget_9"]["two_qubit_gates"] for r in rs_runs + ea_runs]) + 1.2)
    ax2.set_ylim(86.0, 102.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.8, loc="lower right", frameon=True)

    fig.suptitle("Controlled Comparison: Evolutionary Search vs. Random Search (5 Seeds, maxiter=25)", fontsize=10.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "search_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. search_seed_variability.png: Per-seed bar comparison + runtime comparison
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=300)
    seeds = [r["seed"] for r in ea_runs]
    x = np.arange(len(seeds))
    w = 0.27

    rs_f = [r["best_at_budget_9"]["fitness"] for r in rs_runs]
    ea9_f = [r["best_at_budget_9"]["fitness"] for r in ea_runs]
    eaf_f = [r["best_full_3gen"]["fitness"] for r in ea_runs]

    ax3 = axes2[0]
    b1 = ax3.bar(x - w, rs_f, width=w, color="#616A6B", edgecolor="#111111", label="Random Search (9 unique)")
    b2 = ax3.bar(x, ea9_f, width=w, color="#2E86C1", edgecolor="#111111", label="Evolutionary (first 9 unique)")
    b3 = ax3.bar(x + w, eaf_f, width=w, color="#1B4F72", edgecolor="#111111", label="Evolutionary (full 3 gens)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=45)
    ymin = max(0.0, min(rs_f + ea9_f + eaf_f) - 0.04)
    ymax = min(0.75, max(rs_f + ea9_f + eaf_f) + 0.05)
    ax3.set_ylim(ymin, ymax)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=8.4)
    ax3.set_ylabel("Best Validation Fitness F(A)", fontsize=9.2, fontweight="bold")
    ax3.set_title("(a) Seed-by-Seed Best Validation Fitness", fontsize=10.0, fontweight="bold")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(fontsize=7.3, loc="lower right", frameon=True)

    ax4 = axes2[1]
    rs_t = [r["total_runtime_seconds"] for r in rs_runs]
    ea9_t = [r["runtime_to_9_unique_seconds"] for r in ea_runs]
    eaf_t = [r["total_runtime_seconds"] for r in ea_runs]
    ax4.bar(x - w, rs_t, width=w, color="#616A6B", edgecolor="#111111", label="Random (9 unique)")
    ax4.bar(x, ea9_t, width=w, color="#2E86C1", edgecolor="#111111", label="EA (to 9 unique)")
    ax4.bar(x + w, eaf_t, width=w, color="#1B4F72", edgecolor="#111111", label="EA (full 3 gens)")
    ax4.set_xticks(x)
    ax4.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=8.4)
    ax4.set_ylabel("Wall-Clock Runtime (seconds)", fontsize=9.2, fontweight="bold")
    ax4.set_title("(b) Wall-Clock Execution Time Across Seeds", fontsize=10.0, fontweight="bold")
    ax4.grid(axis="y", linestyle=":", alpha=0.45)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.legend(fontsize=7.3, loc="upper right", frameon=True)

    fig2.suptitle("Seed Variability & Computational Cost: Evolutionary vs. Random Search", fontsize=10.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "search_seed_variability.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig2)


def summarize(ea_runs: list[dict[str, Any]], rs_runs: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=float)
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return {
            "mean": round(float(arr.mean()), 6),
            "std": round(sd, 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
        }

    rs_fit = [r["best_at_budget_9"]["fitness"] for r in rs_runs]
    ea9_fit = [r["best_at_budget_9"]["fitness"] for r in ea_runs]
    eaf_fit = [r["best_full_3gen"]["fitness"] for r in ea_runs]

    ea_wins_9 = sum(1 for e, r in zip(ea9_fit, rs_fit) if e > r)
    rs_wins_9 = sum(1 for e, r in zip(ea9_fit, rs_fit) if r > e)
    ties_9 = sum(1 for e, r in zip(ea9_fit, rs_fit) if abs(e - r) < 1e-12)

    ea_wins_f = sum(1 for e, r in zip(eaf_fit, rs_fit) if e > r)
    rs_wins_f = sum(1 for e, r in zip(eaf_fit, rs_fit) if r > e)
    ties_f = sum(1 for e, r in zip(eaf_fit, rs_fit) if abs(e - r) < 1e-12)

    return {
        "n_seeds": len(ea_runs),
        "seeds": [r["seed"] for r in ea_runs],
        "random_search_budget9": {
            "best_fitness": stats(rs_fit),
            "val_accuracy": stats([r["best_at_budget_9"]["val_accuracy"] for r in rs_runs]),
            "test_accuracy": stats([r["best_at_budget_9"]["test_accuracy"] for r in rs_runs]),
            "cx_gates": stats([r["best_at_budget_9"]["two_qubit_gates"] for r in rs_runs]),
            "depth": stats([r["best_at_budget_9"]["circuit_depth"] for r in rs_runs]),
            "runtime_seconds": stats([r["total_runtime_seconds"] for r in rs_runs]),
        },
        "evolutionary_search_budget9": {
            "best_fitness": stats(ea9_fit),
            "val_accuracy": stats([r["best_at_budget_9"]["val_accuracy"] for r in ea_runs]),
            "test_accuracy": stats([r["best_at_budget_9"]["test_accuracy"] for r in ea_runs]),
            "cx_gates": stats([r["best_at_budget_9"]["two_qubit_gates"] for r in ea_runs]),
            "depth": stats([r["best_at_budget_9"]["circuit_depth"] for r in ea_runs]),
            "runtime_seconds": stats([r["runtime_to_9_unique_seconds"] for r in ea_runs]),
        },
        "evolutionary_search_full_3gen": {
            "best_fitness": stats(eaf_fit),
            "val_accuracy": stats([r["best_full_3gen"]["val_accuracy"] for r in ea_runs]),
            "test_accuracy": stats([r["best_full_3gen"]["test_accuracy"] for r in ea_runs]),
            "cx_gates": stats([r["best_full_3gen"]["two_qubit_gates"] for r in ea_runs]),
            "depth": stats([r["best_full_3gen"]["circuit_depth"] for r in ea_runs]),
            "unique_evaluations": stats([r["unique_architectures_evaluated"] for r in ea_runs]),
            "cache_hits": stats([r["cache_hits"] for r in ea_runs]),
            "runtime_seconds": stats([r["total_runtime_seconds"] for r in ea_runs]),
            "improved_after_gen1_count": sum(1 for r in ea_runs if r["improved_after_gen1"]),
        },
        "head_to_head_at_budget9": {"evolutionary_wins": ea_wins_9, "ties": ties_9, "random_wins": rs_wins_9},
        "head_to_head_full_3gen_vs_random9": {"evolutionary_wins": ea_wins_f, "ties": ties_f, "random_wins": rs_wins_f},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: Paired Evolutionary vs Random Search Benchmark")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024, 2025, 2026])
    parser.add_argument("--budget", type=int, default=9)
    parser.add_argument("--maxiter", type=int, default=25)
    args = parser.parse_args()

    data = np.load(PROJ_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    out_dir = PROJ_ROOT / "experiments" / "results" / "improvements"
    fig_dir = PROJ_ROOT / "experiments" / "figures" / "improvements"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    space = ArchitectureSpace()
    fit_calc = FitnessCalculator(w_performance=0.5, w_complexity=0.3, w_robustness=0.2)

    rs_runs: list[dict[str, Any]] = []
    ea_runs: list[dict[str, Any]] = []

    for seed in args.seeds:
        print(f"\n=== Seed {seed}: Running Evolutionary Search & Random Search (budget={args.budget}, maxiter={args.maxiter}) ===", flush=True)

        # 1. Evolutionary Search (independent evaluator)
        ea_sm = SeedManager(global_seed=seed)
        ea_train_seed = ea_sm.derive_seed("vqc_evaluator")
        ea_eval = ChronologicalEvaluator(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            fitness_calculator=fit_calc,
            maxiter=args.maxiter,
            training_seed=ea_train_seed,
            evaluate_noise=True,
            enable_cache=True,
        )
        ea_engine = EvolutionarySearchEngine(
            evaluator=ea_eval,
            population_size=6,
            max_generations=3,
            elite_count=2,
            space=space,
            seed_manager=ea_sm,
        )
        ea_res = ea_engine.run()
        ea_valid = [r for r in ea_eval.unique_trace if r["success"]]
        ea_gen1_best = max(ea_valid[:6], key=lambda r: r["fitness"])
        ea_at9 = max(ea_valid[: args.budget], key=lambda r: r["fitness"])
        ea_full = max(ea_valid, key=lambda r: r["fitness"])
        ea_winner_gen = next(
            (int(g.generation) for g in ea_res.generation_history if ea_res.best_candidate.arch_id in [c.arch_id for c in g.candidates]),
            None,
        )
        ea_test_full = predefined_test_eval(ea_full["config"], X_train, y_train, X_test, y_test, args.maxiter, seed)
        ea_test_9 = ea_test_full if ea_at9["arch_id"] == ea_full["arch_id"] else predefined_test_eval(ea_at9["config"], X_train, y_train, X_test, y_test, args.maxiter, seed)
        ea_time_9 = ea_eval.unique_trace[args.budget - 1]["elapsed_wall_seconds"] if len(ea_eval.unique_trace) >= args.budget else float(ea_res.total_runtime_seconds)

        ea_runs.append(
            {
                "experiment_run_id": ea_res.experiment_run_id,
                "seed": seed,
                "training_seed_vqc": ea_train_seed,
                "search_algorithm": "evolutionary_search",
                "total_runtime_seconds": float(ea_res.total_runtime_seconds),
                "runtime_to_9_unique_seconds": float(ea_time_9),
                "total_evaluation_attempts": int(ea_eval.total_evaluations + ea_eval.cache_hits),
                "unique_architectures_evaluated": int(ea_res.unique_architectures_evaluated),
                "cache_hits": int(ea_res.cache_hits),
                "failed_evaluations": sum(1 for r in ea_eval.unique_trace if not r["success"]),
                "winner_generation": ea_winner_gen,
                "improved_after_gen1": bool(ea_full["fitness"] > ea_gen1_best["fitness"]),
                "gen1_best_fitness": float(ea_gen1_best["fitness"]),
                "best_at_budget_9": {**ea_at9, **ea_test_9},
                "best_full_3gen": {**ea_full, **ea_test_full},
                "unique_trace": ea_eval.unique_trace,
            }
        )

        # 2. Random Search (completely separate evaluator & decoupled sampling RNG, same training_seed)
        rs_sm = SeedManager(global_seed=seed)
        rs_train_seed = rs_sm.derive_seed("vqc_evaluator")
        rs_eval = ChronologicalEvaluator(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            fitness_calculator=fit_calc,
            maxiter=args.maxiter,
            training_seed=rs_train_seed,
            evaluate_noise=True,
            enable_cache=True,
        )
        rs_engine = RandomSearchEngine(
            evaluator=rs_eval,
            max_unique_evaluations=args.budget,
            space=space,
            seed_manager=rs_sm,
        )
        rs_res = rs_engine.run()
        rs_valid = [r for r in rs_eval.unique_trace if r["success"]]
        rs_best = max(rs_valid, key=lambda r: r["fitness"])
        rs_test = predefined_test_eval(rs_best["config"], X_train, y_train, X_test, y_test, args.maxiter, seed)

        rs_runs.append(
            {
                "experiment_run_id": rs_res.experiment_run_id,
                "seed": seed,
                "training_seed_vqc": rs_train_seed,
                "search_algorithm": "random_search",
                "total_runtime_seconds": float(rs_res.total_runtime_seconds),
                "total_evaluation_attempts": int(rs_res.total_evaluations + rs_res.cache_hits),
                "unique_architectures_evaluated": int(rs_res.unique_architectures_evaluated),
                "cache_hits": int(rs_res.cache_hits),
                "failed_evaluations": int(rs_res.failed_evaluations),
                "best_at_budget_9": {**rs_best, **rs_test},
                "fitness_trajectory": [round(float(x), 6) for x in rs_res.fitness_trajectory],
                "unique_trace": rs_eval.unique_trace,
            }
        )

        # Incremental atomic persistence after every seed
        summary = summarize(ea_runs, rs_runs)
        with open(out_dir / "random_search_results.json", "w", encoding="utf-8") as f:
            json.dump({"experiment_id": generate_experiment_id("RND-MULTI"), "runs": rs_runs}, f, indent=2)
        with open(out_dir / "evolutionary_search_multiseed.json", "w", encoding="utf-8") as f:
            json.dump({"experiment_id": generate_experiment_id("EA-MULTI"), "runs": ea_runs}, f, indent=2)
        with open(out_dir / "search_comparison_summary.json", "w", encoding="utf-8") as f:
            json.dump({"experiment_id": generate_experiment_id("SEARCH-CMP"), "summary": summary}, f, indent=2)

        print(
            f"Seed {seed}: EA@9 F={ea_at9['fitness']:.4f} (CX={ea_at9['two_qubit_gates']}, d={ea_at9['circuit_depth']}, gen={ea_winner_gen}, {ea_time_9:.1f}s) | "
            f"RS@9 F={rs_best['fitness']:.4f} (CX={rs_best['two_qubit_gates']}, d={rs_best['circuit_depth']}, {rs_res.total_runtime_seconds:.1f}s)",
            flush=True,
        )

    make_comparison_plots(ea_runs, rs_runs, fig_dir)
    print("\nCompleted Phase 4 5-seed comparison and saved figures cleanly.", flush=True)


if __name__ == "__main__":
    main()
