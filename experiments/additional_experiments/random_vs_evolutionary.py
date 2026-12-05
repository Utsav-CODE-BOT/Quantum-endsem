"""Standalone Experiment 2: Random Search vs. Evolutionary Search across multiple seeds.

Matches the repository architecture space, COBYLA maxiter=25 budget, Medium Noise (1,024 shots),
and three-objective scalar fitness F(A) = 0.50*P - 0.30*C + 0.20*R.

Compares:
- Random Search with budget = 9 unique architecture evaluations
- Evolutionary Search (pop_size=6, max_generations=3, elite_count=2)
  both at strict matched budget (= 9 unique evaluations) and full 3-generation completion.

Preserves all existing source modules, search_history.json, and checkpoints untouched.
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

PROJ_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ_ROOT))

from src.evaluation.classification_metrics import compute_classification_metrics
from src.evaluation.evaluator import ArchitectureEvaluator, CandidateEvaluationResult
from src.evaluation.fitness import FitnessCalculator
from src.optimization.architecture_generator import ArchitectureGenerator
from src.optimization.architecture_space import ArchitectureSpace
from src.optimization.evolutionary_search import EvolutionarySearchEngine
from src.quantum.architecture_schema import ArchitectureConfig
from src.quantum.vqc_model import ConfigurableVQC
from src.utils.seed_manager import SeedManager


class TracingEvaluator(ArchitectureEvaluator):
    """Subclasses ArchitectureEvaluator to record chronological unique evaluation trajectory."""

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
                    "success": res.success,
                    "fitness": round(float(res.fitness), 6),
                    "val_accuracy": round(float(res.val_metrics.accuracy), 4),
                    "noisy_val_accuracy": (
                        round(float(res.noisy_val_metrics.accuracy), 4)
                        if res.noisy_val_metrics is not None
                        else None
                    ),
                    "circuit_depth": int(res.circuit_metadata.circuit_depth),
                    "two_qubit_gates": int(res.circuit_metadata.two_qubit_gates),
                    "total_gates": int(res.circuit_metadata.total_gates),
                    "num_parameters": int(res.circuit_metadata.num_trainable_parameters),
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
                    "training_time_seconds": res.training_time_seconds,
                    "cumulative_elapsed_seconds": round(time.perf_counter() - self.t_init, 2),
                }
            )
        return res


def evaluate_winner_on_test(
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


def sample_random_unique_architectures(
    space: ArchitectureSpace,
    rng: np.random.Generator,
    n_unique: int,
) -> list[ArchitectureConfig]:
    """Sample n_unique distinct architectures uniformly using exact ArchitectureSpace rules."""
    gen = ArchitectureGenerator(space=space, seed_manager=SeedManager(global_seed=0))
    gen.rng = rng
    return gen.sample_population(n_unique)


def run_single_seed(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    maxiter: int = 25,
    budget_unique: int = 9,
) -> dict[str, Any]:
    space = ArchitectureSpace()
    fitness_calc = FitnessCalculator(w_performance=0.5, w_complexity=0.3, w_robustness=0.2)

    # --- 1. Evolutionary Search (independent evaluator & cache) ---
    ea_seed_mgr = SeedManager(global_seed=seed)
    ea_eval = TracingEvaluator(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        fitness_calculator=fitness_calc,
        maxiter=maxiter,
        training_seed=ea_seed_mgr.derive_seed("vqc_evaluator"),
        evaluate_noise=True,
        enable_cache=True,
    )
    t0_ea = time.perf_counter()
    engine = EvolutionarySearchEngine(
        evaluator=ea_eval,
        space=space,
        population_size=6,
        max_generations=3,
        elite_count=2,
        seed_manager=ea_seed_mgr,
    )
    ea_res = engine.run()
    ea_runtime = time.perf_counter() - t0_ea

    ea_valid_trace = [r for r in ea_eval.unique_trace if r["success"]]
    ea_gen1_best = max(ea_valid_trace[:6], key=lambda r: r["fitness"])
    ea_at_budget = max(ea_valid_trace[:budget_unique], key=lambda r: r["fitness"])
    ea_overall_best = max(ea_valid_trace, key=lambda r: r["fitness"])

    # Determine earliest generation that discovered overall winner
    winner_id = ea_res.best_candidate.arch_id
    winner_gen = None
    for gen_rec in ea_res.generation_history:
        if winner_id in [c.arch_id for c in gen_rec.candidates]:
            winner_gen = int(gen_rec.generation)
            break

    ea_test_final = evaluate_winner_on_test(
        ea_overall_best["config"], X_train, y_train, X_test, y_test, maxiter=maxiter, seed=seed
    )
    ea_test_at_9 = (
        ea_test_final
        if ea_at_budget["arch_id"] == ea_overall_best["arch_id"]
        else evaluate_winner_on_test(
            ea_at_budget["config"], X_train, y_train, X_test, y_test, maxiter=maxiter, seed=seed
        )
    )

    # --- 2. Random Search (independent evaluator & RNG stream, same training seed) ---
    rs_seed_mgr = SeedManager(global_seed=seed)
    rs_rng = rs_seed_mgr.get_numpy_rng("random_search_only")
    rs_eval = TracingEvaluator(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        fitness_calculator=fitness_calc,
        maxiter=maxiter,
        training_seed=rs_seed_mgr.derive_seed("vqc_evaluator"),
        evaluate_noise=True,
        enable_cache=True,
    )
    t0_rs = time.perf_counter()
    rs_candidates = sample_random_unique_architectures(space, rs_rng, budget_unique)
    for cand in rs_candidates:
        rs_eval.evaluate(cand)
    rs_runtime = time.perf_counter() - t0_rs

    rs_valid_trace = [r for r in rs_eval.unique_trace if r["success"]]
    rs_best = max(rs_valid_trace, key=lambda r: r["fitness"])
    rs_test = evaluate_winner_on_test(
        rs_best["config"], X_train, y_train, X_test, y_test, maxiter=maxiter, seed=seed
    )

    # Time to reach 9 unique evaluations in EA
    ea_time_at_9 = (
        ea_eval.unique_trace[budget_unique - 1]["cumulative_elapsed_seconds"]
        if len(ea_eval.unique_trace) >= budget_unique
        else round(ea_runtime, 2)
    )

    return {
        "seed": seed,
        "training_seed_vqc": ea_seed_mgr.derive_seed("vqc_evaluator"),
        "evolutionary_search": {
            "total_runtime_seconds": round(ea_runtime, 2),
            "runtime_to_9_unique_seconds": ea_time_at_9,
            "unique_architectures_evaluated": int(ea_res.unique_architectures_evaluated),
            "cache_hits": int(ea_res.cache_hits),
            "stop_reason": ea_res.stop_reason,
            "winner_discovered_in_generation": winner_gen,
            "winner_first_unique_eval_idx": ea_overall_best["unique_eval_idx"],
            "gen1_best_fitness": ea_gen1_best["fitness"],
            "improved_after_gen1": ea_overall_best["fitness"] > ea_gen1_best["fitness"],
            "at_budget_9": {
                **ea_at_budget,
                **ea_test_at_9,
            },
            "full_3gen_best": {
                **ea_overall_best,
                **ea_test_final,
            },
            "generation_summary": [
                {
                    "generation": g.generation,
                    "best_arch_id": g.best_candidate.arch_id,
                    "best_fitness": round(float(g.best_fitness), 6),
                    "avg_fitness": round(float(g.avg_fitness), 6),
                    "elapsed_time_seconds": round(float(g.elapsed_time_seconds), 2),
                }
                for g in ea_res.generation_history
            ],
            "unique_trace": ea_eval.unique_trace,
        },
        "random_search": {
            "total_runtime_seconds": round(rs_runtime, 2),
            "unique_architectures_evaluated": len(rs_eval.unique_trace),
            "best": {
                **rs_best,
                **rs_test,
            },
            "unique_trace": rs_eval.unique_trace,
        },
        "comparison_at_budget_9": {
            "ea_fitness_minus_rs_fitness": round(ea_at_budget["fitness"] - rs_best["fitness"], 6),
            "ea_3gen_fitness_minus_rs_fitness": round(ea_overall_best["fitness"] - rs_best["fitness"], 6),
            "winner_at_9": (
                "Evolutionary"
                if ea_at_budget["fitness"] > rs_best["fitness"]
                else ("Random" if rs_best["fitness"] > ea_at_budget["fitness"] else "Tie")
            ),
            "winner_full_3gen": (
                "Evolutionary"
                if ea_overall_best["fitness"] > rs_best["fitness"]
                else ("Random" if rs_best["fitness"] > ea_overall_best["fitness"] else "Tie")
            ),
        },
    }


def make_search_figure(per_seed: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    seeds = [r["seed"] for r in per_seed]
    x = np.arange(len(seeds))
    w = 0.26

    rs_fit = [r["random_search"]["best"]["fitness"] for r in per_seed]
    ea9_fit = [r["evolutionary_search"]["at_budget_9"]["fitness"] for r in per_seed]
    eaf_fit = [r["evolutionary_search"]["full_3gen_best"]["fitness"] for r in per_seed]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)

    # Panel A: Fitness by seed
    ax = axes[0]
    b1 = ax.bar(x - w, rs_fit, width=w, label="Random Search (9 unique)", color="#7F8C8D", edgecolor="#222")
    b2 = ax.bar(x, ea9_fit, width=w, label="Evolutionary (first 9 unique)", color="#2874A6", edgecolor="#222")
    b3 = ax.bar(x + w, eaf_fit, width=w, label="Evolutionary (full 3 gens)", color="#1B4F72", edgecolor="#222")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=45)

    ymin = max(0.0, min(rs_fit + ea9_fit + eaf_fit) - 0.04)
    ymax = min(0.75, max(rs_fit + ea9_fit + eaf_fit) + 0.045)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=8.5)
    ax.set_ylabel("Best Validation Scalar Fitness F(A)", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Best Fitness Across Seeds", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.6, frameon=True, loc="lower right")

    # Panel B: Anytime best-so-far curves across unique evaluation index 1..9
    ax2 = axes[1]
    max_b = 9
    rs_curves = []
    ea_curves = []
    for r in per_seed:
        r_best = []
        cur = -999.0
        for item in r["random_search"]["unique_trace"][:max_b]:
            cur = max(cur, item["fitness"] if item["success"] else -999.0)
            r_best.append(cur)
        rs_curves.append(r_best)

        e_best = []
        cur = -999.0
        tr = [it for it in r["evolutionary_search"]["unique_trace"][:max_b]]
        while len(tr) < max_b:
            tr.append(tr[-1])
        for item in tr:
            cur = max(cur, item["fitness"] if item["success"] else -999.0)
            e_best.append(cur)
        ea_curves.append(e_best)

    rs_mat = np.array(rs_curves)
    ea_mat = np.array(ea_curves)
    evals = np.arange(1, max_b + 1)

    rs_mean, rs_std = rs_mat.mean(axis=0), rs_mat.std(axis=0)
    ea_mean, ea_std = ea_mat.mean(axis=0), ea_mat.std(axis=0)

    ax2.plot(evals, rs_mean, marker="s", linestyle="--", color="#7F8C8D", linewidth=1.8, label="Random Search (mean ± sd)")
    ax2.fill_between(evals, rs_mean - rs_std, rs_mean + rs_std, color="#7F8C8D", alpha=0.14)
    ax2.plot(evals, ea_mean, marker="o", linestyle="-", color="#1B4F72", linewidth=2.0, label="Evolutionary Search (mean ± sd)")
    ax2.fill_between(evals, ea_mean - ea_std, ea_mean + ea_std, color="#1B4F72", alpha=0.14)
    ax2.axvline(6.5, color="#B03A2E", linestyle=":", linewidth=1.1)
    ax2.text(6.6, min(rs_mean.min(), ea_mean.min()), "Gen 1 ends (6 random)\nEA operators start →", fontsize=7.6, color="#B03A2E", va="bottom")

    ax2.set_xticks(evals)
    ax2.set_xlabel("Unique Candidate Evaluations", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Best-So-Far Validation Fitness", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) Anytime Best-So-Far Convergence (Budget = 9)", fontsize=10.0, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.8, frameon=True, loc="lower right")

    fig.suptitle(
        "Random Search vs. Evolutionary Search Across Seeds (maxiter=25, Medium Noise 1,024 Shots)",
        fontsize=10.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def compute_aggregate(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    rs_fit = [r["random_search"]["best"]["fitness"] for r in per_seed]
    ea9_fit = [r["evolutionary_search"]["at_budget_9"]["fitness"] for r in per_seed]
    eaf_fit = [r["evolutionary_search"]["full_3gen_best"]["fitness"] for r in per_seed]
    rs_t = [r["random_search"]["total_runtime_seconds"] for r in per_seed]
    ea9_t = [r["evolutionary_search"]["runtime_to_9_unique_seconds"] for r in per_seed]
    eaf_t = [r["evolutionary_search"]["total_runtime_seconds"] for r in per_seed]
    ea_u = [r["evolutionary_search"]["unique_architectures_evaluated"] for r in per_seed]
    rs_cx = [r["random_search"]["best"]["two_qubit_gates"] for r in per_seed]
    ea9_cx = [r["evolutionary_search"]["at_budget_9"]["two_qubit_gates"] for r in per_seed]
    eaf_cx = [r["evolutionary_search"]["full_3gen_best"]["two_qubit_gates"] for r in per_seed]
    rs_d = [r["random_search"]["best"]["circuit_depth"] for r in per_seed]
    ea9_d = [r["evolutionary_search"]["at_budget_9"]["circuit_depth"] for r in per_seed]
    eaf_d = [r["evolutionary_search"]["full_3gen_best"]["circuit_depth"] for r in per_seed]
    rs_test = [r["random_search"]["best"]["test_accuracy"] for r in per_seed]
    ea9_test = [r["evolutionary_search"]["at_budget_9"]["test_accuracy"] for r in per_seed]
    eaf_test = [r["evolutionary_search"]["full_3gen_best"]["test_accuracy"] for r in per_seed]

    def stats(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=float)
        return {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std()), 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
        }

    wins9 = sum(1 for r in per_seed if r["comparison_at_budget_9"]["winner_at_9"] == "Evolutionary")
    ties9 = sum(1 for r in per_seed if r["comparison_at_budget_9"]["winner_at_9"] == "Tie")
    losses9 = sum(1 for r in per_seed if r["comparison_at_budget_9"]["winner_at_9"] == "Random")

    winsf = sum(1 for r in per_seed if r["comparison_at_budget_9"]["winner_full_3gen"] == "Evolutionary")
    tiesf = sum(1 for r in per_seed if r["comparison_at_budget_9"]["winner_full_3gen"] == "Tie")
    lossesf = sum(1 for r in per_seed if r["comparison_at_budget_9"]["winner_full_3gen"] == "Random")

    improved_gen23 = sum(1 for r in per_seed if r["evolutionary_search"]["improved_after_gen1"])

    return {
        "n_seeds": len(per_seed),
        "random_search_9_unique": {
            "fitness": stats(rs_fit),
            "runtime_s": stats(rs_t),
            "cx_gates": stats(rs_cx),
            "depth": stats(rs_d),
            "test_accuracy": stats(rs_test),
        },
        "evolutionary_search_at_9_unique": {
            "fitness": stats(ea9_fit),
            "runtime_s": stats(ea9_t),
            "cx_gates": stats(ea9_cx),
            "depth": stats(ea9_d),
            "test_accuracy": stats(ea9_test),
        },
        "evolutionary_search_full_3gen": {
            "fitness": stats(eaf_fit),
            "runtime_s": stats(eaf_t),
            "unique_evals": stats(ea_u),
            "cx_gates": stats(eaf_cx),
            "depth": stats(eaf_d),
            "test_accuracy": stats(eaf_test),
            "improved_beyond_gen1_count": improved_gen23,
        },
        "head_to_head_at_9_unique": {"evolutionary_wins": wins9, "ties": ties9, "random_wins": losses9},
        "head_to_head_full_3gen_vs_random9": {"evolutionary_wins": winsf, "ties": tiesf, "random_wins": lossesf},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Random Search vs Evolutionary Search comparison")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 19, 101, 2026], help="Seeds to evaluate")
    parser.add_argument("--budget", type=int, default=9, help="Unique architecture evaluation budget for Random Search")
    parser.add_argument("--maxiter", type=int, default=25, help="COBYLA iterations per candidate evaluation")
    args = parser.parse_args()

    data = np.load(PROJ_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    out_dir = PROJ_ROOT / "experiments" / "additional_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "random_vs_evolutionary_results.json"
    out_fig = out_dir / "fig_random_vs_evolutionary.png"

    per_seed: list[dict[str, Any]] = []
    for s in args.seeds:
        print(f"\n--- Running Seed {s} (EA pop=6,gen=3 vs Random budget={args.budget}, maxiter={args.maxiter}) ---", flush=True)
        res = run_single_seed(
            seed=s,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            maxiter=args.maxiter,
            budget_unique=args.budget,
        )
        per_seed.append(res)
        agg = compute_aggregate(per_seed)
        payload = {
            "experiment_id": "EXP-FOLLOWUP-RANDOM-VS-EVOLUTIONARY",
            "protocol": {
                "architecture_space": "Default ArchitectureSpace (4 qubits, layers 1-5, 6 rotation sets, 4 entanglements, freq 1-2)",
                "fitness": "0.50*ValAcc - 0.30*Complexity + 0.20*NoiseRobustness",
                "noise_model": "Medium_Noise (1q=0.001, 2q=0.01, readout=0.015, shots=1024)",
                "optimizer": f"COBYLA maxiter={args.maxiter}",
                "ea_config": "population_size=6, max_generations=3, elite_count=2, tournament=3, cx=0.7, mut=0.3",
                "random_budget_unique": args.budget,
                "seeds": args.seeds,
            },
            "aggregate": agg,
            "per_seed": per_seed,
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        ea9 = res["evolutionary_search"]["at_budget_9"]
        eaf = res["evolutionary_search"]["full_3gen_best"]
        rsb = res["random_search"]["best"]
        print(
            f"Seed {s}: EA@9 F={ea9['fitness']:.4f} (CX={ea9['two_qubit_gates']}, d={ea9['circuit_depth']}, {res['evolutionary_search']['runtime_to_9_unique_seconds']:.1f}s) | "
            f"EA-3gen F={eaf['fitness']:.4f} (evals={res['evolutionary_search']['unique_architectures_evaluated']}, gen={res['evolutionary_search']['winner_discovered_in_generation']}, {res['evolutionary_search']['total_runtime_seconds']:.1f}s) | "
            f"RS@9 F={rsb['fitness']:.4f} (CX={rsb['two_qubit_gates']}, d={rsb['circuit_depth']}, {res['random_search']['total_runtime_seconds']:.1f}s)",
            flush=True,
        )

    make_search_figure(per_seed, out_fig)
    print(f"\nCompleted {len(per_seed)} seeds. Saved JSON={out_json} and Figure={out_fig}", flush=True)


if __name__ == "__main__":
    main()
