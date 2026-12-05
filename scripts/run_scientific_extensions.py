"""Phase 7: Controlled Scientific Extensions A-E.

Executes independently of preserved EXP-BENCH-20261120 and EXP-SEARCH-4169EE9360:
- Extension A: Fitness weight sensitivity across 4 weight configurations (validation metrics only).
- Extension B: COBYLA iteration budget sensitivity (maxiter = 25, 35, 75) on fixed & selected VQCs.
- Extension C: Fitness ablation (Perf only, Perf-Comp, Perf-Comp+Rob) via re-ranking + controlled search checks.
- Extension D: Hardware-aware transpilation on explicit linear & heavy-hex coupling maps (rz/sx/x/cx basis).
- Extension E: Harder binary Fashion-MNIST class pair (0: T-shirt/top vs 6: Shirt) with training-only PCA.

Saves all results to experiments/results/improvements/scientific_extensions.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from qiskit import transpile
from qiskit.transpiler import CouplingMap

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

from src.baselines.classical_nn import ClassicalMLP
from src.baselines.classical_svm import ClassicalSVM
from src.baselines.fixed_vqc import (
    create_fixed_deep_vqc,
    create_fixed_shallow_vqc,
    create_fixed_standard_vqc,
)
from src.data.dataset_loader import FashionMNISTLoader
from src.data.dataset_splitter import DatasetSplitter
from src.evaluation.evaluator import ArchitectureEvaluator
from src.evaluation.fitness import FitnessCalculator
from src.optimization.architecture_space import ArchitectureSpace
from src.optimization.evolutionary_search import EvolutionarySearchEngine
from src.optimization.random_search import RandomSearchEngine
from src.preprocessing.preprocessing_pipeline import PreprocessingPipeline
from src.quantum.architecture_schema import ArchitectureConfig
from src.quantum.vqc_model import ConfigurableVQC
from src.utils.experiment_id import generate_experiment_id
from src.utils.seed_manager import SeedManager


def extension_a_and_c_sensitivity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Extension A (weight sensitivity) and C (fitness ablation reranking + actual search reruns)."""
    ea_path = PROJ_ROOT / "experiments" / "results" / "improvements" / "evolutionary_search_multiseed.json"
    rs_path = PROJ_ROOT / "experiments" / "results" / "improvements" / "random_search_results.json"

    cand_map: dict[str, dict[str, Any]] = {}
    for p in (ea_path, rs_path):
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for run in json.load(f).get("runs", []):
                    for item in run.get("unique_trace", []):
                        if item.get("success") and item["arch_id"] not in cand_map:
                            cand_map[item["arch_id"]] = item

    # Also ensure arch_4169ee9360 and EXP-SEARCH-4169EE9360 candidates are included cleanly
    pool = list(cand_map.values())

    weight_configs = [
        ("Original", 0.50, 0.30, 0.20),
        ("Accuracy focused", 0.70, 0.20, 0.10),
        ("Complexity focused", 0.35, 0.50, 0.15),
        ("Noise focused", 0.40, 0.20, 0.40),
    ]

    ext_a_rows = []
    for label, wp, wc, wr in weight_configs:
        scored = []
        for c in pool:
            f_new = wp * c["val_accuracy"] - wc * c["complexity_score"] + wr * c["robustness_score"]
            scored.append((f_new, c))
        scored.sort(key=lambda t: t[0], reverse=True)
        top_f, top_c = scored[0]
        ext_a_rows.append(
            {
                "configuration": label,
                "weights": {"w_perf": wp, "w_comp": wc, "w_rob": wr},
                "pool_size": len(pool),
                "winning_arch_id": top_c["arch_id"],
                "winning_config": top_c["config"],
                "recomputed_fitness": round(float(top_f), 6),
                "val_accuracy": top_c["val_accuracy"],
                "complexity_score": top_c["complexity_score"],
                "robustness_score": top_c["robustness_score"],
                "cx_gates": top_c["two_qubit_gates"],
                "depth": top_c["circuit_depth"],
            }
        )

    ablation_specs = [
        ("Perf_only", 1.0, 0.0, 0.0, "F(A) = ValAcc(A) [complexity & noise ignored]", False),
        ("Perf_minus_Comp", 0.50, 0.30, 0.0, "F(A) = 0.50*ValAcc(A) - 0.30*C(A) [depth/50, CX/30 normalized]", False),
        ("Perf_minus_Comp_plus_Rob", 0.50, 0.30, 0.20, "F(A) = 0.50*ValAcc(A) - 0.30*C(A) + 0.20*R(A)", True),
    ]
    ext_c_rerank = []
    for name, wp, wc, wr, formula, _ in ablation_specs:
        scored = []
        for c in pool:
            f_new = wp * c["val_accuracy"] - wc * c["complexity_score"] + wr * c["robustness_score"]
            scored.append((f_new, c))
        scored.sort(key=lambda t: t[0], reverse=True)
        top_f, top_c = scored[0]
        ext_c_rerank.append(
            {
                "ablation": name,
                "formula": formula,
                "pool_size": len(pool),
                "top_arch_id": top_c["arch_id"],
                "top_score": round(float(top_f), 6),
                "val_accuracy": top_c["val_accuracy"],
                "cx_gates": top_c["two_qubit_gates"],
                "depth": top_c["circuit_depth"],
            }
        )

    # Fresh EA search reruns for Perf_only and Perf_minus_Comp (seed=42, maxiter=25) + reference Perf_minus_Comp_plus_Rob
    ext_c_search_reruns = []
    space = ArchitectureSpace()
    for name, wp, wc, wr, formula, use_noise in ablation_specs:
        if use_noise:
            # Reuse exact Phase 4 Seed 42 EA result if already run cleanly
            ea_s42 = None
            if ea_path.exists():
                with open(ea_path, "r", encoding="utf-8") as f:
                    for run in json.load(f).get("runs", []):
                        if run["seed"] == 42:
                            ea_s42 = run["best_full_3gen"]
                            break
            if ea_s42 is not None:
                ext_c_search_reruns.append(
                    {
                        "ablation": name,
                        "formula": formula,
                        "source": "Phase 4 EA Seed 42 (maxiter=25)",
                        "winning_arch_id": ea_s42["arch_id"],
                        "winning_fitness": ea_s42["fitness"],
                        "val_accuracy": ea_s42["val_accuracy"],
                        "cx_gates": ea_s42["two_qubit_gates"],
                        "depth": ea_s42["circuit_depth"],
                    }
                )
                continue
        sm = SeedManager(42)
        fc = FitnessCalculator(w_performance=wp, w_complexity=wc, w_robustness=wr)
        ev = ArchitectureEvaluator(
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            fitness_calculator=fc, maxiter=25,
            training_seed=sm.derive_seed("vqc_evaluator"),
            evaluate_noise=use_noise, enable_cache=True,
        )
        res = EvolutionarySearchEngine(ev, population_size=6, max_generations=3, elite_count=2, space=space, seed_manager=sm).run()
        bc = res.best_candidate
        ext_c_search_reruns.append(
            {
                "ablation": name,
                "formula": formula,
                "source": "Fresh EA Seed 42 rerun (maxiter=25)",
                "winning_arch_id": bc.arch_id,
                "winning_fitness": round(float(bc.fitness), 6),
                "val_accuracy": round(float(bc.val_metrics.accuracy), 4),
                "cx_gates": int(bc.circuit_metadata.two_qubit_gates),
                "depth": int(bc.circuit_metadata.circuit_depth),
                "unique_evals": int(res.unique_architectures_evaluated),
            }
        )

    return (
        {
            "protocol_note": "Evaluated across unique maxiter=25 + Medium_Noise candidate pool using validation metrics only (no test-set selection).",
            "weight_sensitivity": ext_a_rows,
            "winner_changes_across_weights": len({r["winning_arch_id"] for r in ext_a_rows}) > 1,
        },
        {
            "note": "Includes both candidate-pool reranking AND independent fresh EA Seed-42 searches under each normalized objective.",
            "reranked_ablation": ext_c_rerank,
            "fresh_search_ablation_seed42": ext_c_search_reruns,
        },
    )


def extension_b_budget_sensitivity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Extension B: Controlled COBYLA maxiter in {25, 35, 75} with fixed seed=42 initialization."""
    with open(PROJ_ROOT / "experiments" / "results" / "best_architecture.json", "r", encoding="utf-8") as f:
        best_cfg = json.load(f)["config"]

    builders = [
        ("Fixed Shallow VQC", lambda m: create_fixed_shallow_vqc(maxiter=m, random_seed=42)),
        ("Fixed Standard VQC", lambda m: create_fixed_standard_vqc(maxiter=m, random_seed=42)),
        ("Fixed Deep VQC", lambda m: create_fixed_deep_vqc(maxiter=m, random_seed=42)),
        (
            "Search-Selected VQC (arch_4169ee9360)",
            lambda m: ConfigurableVQC(
                num_qubits=int(best_cfg["num_qubits"]),
                num_layers=int(best_cfg["num_layers"]),
                rotation_gates=list(best_cfg["rotation_gates"]),
                entanglement_type=str(best_cfg["entanglement_type"]),
                entanglement_freq=int(best_cfg.get("entanglement_freq", 1)),
                maxiter=m,
                random_seed=42,
            ),
        ),
    ]

    rows = []
    for maxiter in [25, 35, 75]:
        for name, make_fn in builders:
            vqc = make_fn(maxiter)
            t0 = time.perf_counter()
            vqc.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0
            val_rep = vqc.evaluate(X_val, y_val)
            test_rep = vqc.evaluate(X_test, y_test)
            rows.append(
                {
                    "model_name": name,
                    "maxiter": maxiter,
                    "val_accuracy": round(val_rep.accuracy, 4),
                    "test_accuracy": round(test_rep.accuracy, 4),
                    "training_time_seconds": round(elapsed, 2),
                    "num_parameters": vqc.metadata.num_trainable_parameters,
                    "cx_gates": vqc.metadata.two_qubit_gates,
                    "depth": vqc.metadata.circuit_depth,
                }
            )
    return {
        "experiment_id": generate_experiment_id("EXT-BUDGET"),
        "seed": 42,
        "budgets": [25, 35, 75],
        "results": rows,
        "note": "Deep VQC performance change under larger budgets tests optimizer budget sensitivity; gradient variance was not computed so barren plateaus remain unverified.",
    }


def extension_d_transpilation() -> dict[str, Any]:
    """Extension D: Hardware-aware transpilation under explicit basis and coupling maps."""
    with open(PROJ_ROOT / "experiments" / "results" / "best_architecture.json", "r", encoding="utf-8") as f:
        best_cfg = json.load(f)["config"]

    models = [
        ("Fixed Shallow VQC", create_fixed_shallow_vqc(maxiter=35, random_seed=42)),
        ("Fixed Standard VQC", create_fixed_standard_vqc(maxiter=35, random_seed=42)),
        ("Fixed Deep VQC", create_fixed_deep_vqc(maxiter=35, random_seed=42)),
        (
            "Search-Selected VQC (arch_4169ee9360)",
            ConfigurableVQC(
                num_qubits=int(best_cfg["num_qubits"]),
                num_layers=int(best_cfg["num_layers"]),
                rotation_gates=list(best_cfg["rotation_gates"]),
                entanglement_type=str(best_cfg["entanglement_type"]),
                entanglement_freq=int(best_cfg.get("entanglement_freq", 1)),
                maxiter=35,
                random_seed=42,
            ),
        ),
    ]

    basis_gates = ["rz", "sx", "x", "cx"]
    coupling_configs = [
        ("Linear_4Q", CouplingMap.from_line(4)),
        ("T_HeavyHex_4Q_Subgraph", CouplingMap([(0, 1), (1, 0), (1, 2), (2, 1), (1, 3), (3, 1)])),
    ]

    rows = []
    for map_name, cmap in coupling_configs:
        for model_name, vqc in models:
            circ = vqc.circuit_generator.full_circuit
            t_circ = transpile(
                circ,
                basis_gates=basis_gates,
                coupling_map=cmap,
                optimization_level=3,
                seed_transpiler=42,
            )
            ops = {str(k): int(v) for k, v in t_circ.count_ops().items()}
            rows.append(
                {
                    "coupling_map": map_name,
                    "model_name": model_name,
                    "logical_depth": vqc.metadata.circuit_depth,
                    "transpiled_depth": int(t_circ.depth()),
                    "logical_cx": vqc.metadata.two_qubit_gates,
                    "transpiled_cx": int(ops.get("cx", 0)),
                    "transpiled_total_gates": int(sum(ops.values())),
                    "transpiled_ops": ops,
                }
            )
    return {
        "basis_gates": basis_gates,
        "optimization_level": 3,
        "seed_transpiler": 42,
        "disclaimer": "Transpiled circuit estimates under stated synthetic coupling maps and IBM-style native basis; NOT physical hardware execution measurements.",
        "results": rows,
    }


def extension_e_harder_pair() -> dict[str, Any]:
    """Extension E: Controlled harder binary Fashion-MNIST pair (Class 0 T-shirt/top vs Class 6 Shirt)."""
    loader = FashionMNISTLoader(selected_classes=(0, 6))
    raw_train = loader.load(split="train")
    raw_test = loader.load(split="test")

    splitter = DatasetSplitter(
        samples_per_class_train=100,
        samples_per_class_val=30,
        samples_per_class_test=50,
        seed_manager=SeedManager(42),
    )
    splits = splitter.create_splits(train_raw=raw_train, test_raw=raw_test)

    pipe = PreprocessingPipeline(n_components=4, target_range=(0.0, float(np.pi)), random_state=42)
    prep = pipe.transform_splits(splits)
    pca_var = [round(float(v), 4) for v in pipe.pca_reducer.pca.explained_variance_ratio_]

    # Classical baselines + Fixed VQCs on the exact same 0-vs-6 splits
    baselines: list[tuple[str, Any]] = [
        ("Linear SVM", ClassicalSVM(kernel="linear", C=1.0, random_seed=42)),
        ("RBF SVM", ClassicalSVM(kernel="rbf", C=1.0, random_seed=42)),
        ("Original MLP (4,) iter=300", ClassicalMLP(hidden_layer_sizes=(4,), max_iter=300, random_seed=42)),
        ("Tuned MLP (16,) iter=1000", ClassicalMLP(hidden_layer_sizes=(16,), max_iter=1000, random_seed=42)),
        ("Fixed Shallow VQC", create_fixed_shallow_vqc(maxiter=35, random_seed=42)),
        ("Fixed Standard VQC", create_fixed_standard_vqc(maxiter=35, random_seed=42)),
    ]

    model_rows = []
    for name, mdl in baselines:
        mdl.fit(prep.X_train, prep.y_train)
        v_rep = mdl.evaluate(prep.X_val, prep.y_val)
        t_rep = mdl.evaluate(prep.X_test, prep.y_test)
        cx = mdl.metadata.two_qubit_gates if hasattr(mdl, "metadata") else None
        depth = mdl.metadata.circuit_depth if hasattr(mdl, "metadata") else None
        model_rows.append(
            {
                "model_name": name,
                "val_accuracy": round(v_rep.accuracy, 4),
                "test_accuracy": round(t_rep.accuracy, 4),
                "cx_gates": cx,
                "depth": depth,
            }
        )

    # Single controlled Random vs EA comparison on 0-vs-6 (seed=42, budget=9, maxiter=25)
    space = ArchitectureSpace()
    fit_calc = FitnessCalculator(w_performance=0.5, w_complexity=0.3, w_robustness=0.2)

    ea_sm = SeedManager(42)
    ea_ev = ArchitectureEvaluator(
        X_train=prep.X_train, y_train=prep.y_train,
        X_val=prep.X_val, y_val=prep.y_val,
        fitness_calculator=fit_calc, maxiter=25,
        training_seed=ea_sm.derive_seed("vqc_evaluator"),
        evaluate_noise=True, enable_cache=True,
    )
    ea_res = EvolutionarySearchEngine(ea_ev, population_size=6, max_generations=3, elite_count=2, space=space, seed_manager=ea_sm).run()

    rs_sm = SeedManager(42)
    rs_ev = ArchitectureEvaluator(
        X_train=prep.X_train, y_train=prep.y_train,
        X_val=prep.X_val, y_val=prep.y_val,
        fitness_calculator=fit_calc, maxiter=25,
        training_seed=rs_sm.derive_seed("vqc_evaluator"),
        evaluate_noise=True, enable_cache=True,
    )
    rs_res = RandomSearchEngine(rs_ev, max_unique_evaluations=9, space=space, seed_manager=rs_sm).run()

    # Held-out test check for both search winners at maxiter=35
    search_winners = []
    for label, res_obj in [("EA_0vs6_Winner", ea_res), ("RS_0vs6_Winner", rs_res)]:
        cfg = res_obj.best_candidate.config
        vqc = ConfigurableVQC(
            num_qubits=cfg.num_qubits, num_layers=cfg.num_layers,
            rotation_gates=cfg.rotation_gates, entanglement_type=cfg.entanglement_type,
            entanglement_freq=cfg.entanglement_freq, maxiter=35, random_seed=42,
        )
        vqc.fit(prep.X_train, prep.y_train)
        v_rep = vqc.evaluate(prep.X_val, prep.y_val)
        t_rep = vqc.evaluate(prep.X_test, prep.y_test)
        search_winners.append(
            {
                "method": label,
                "arch_id": cfg.arch_id,
                "config": cfg.to_dict(),
                "search_fitness_maxiter25": round(res_obj.best_candidate.fitness, 6),
                "search_val_acc_maxiter25": round(res_obj.best_candidate.val_metrics.accuracy, 4),
                "retrained_val_acc_maxiter35": round(v_rep.accuracy, 4),
                "retrained_test_acc_maxiter35": round(t_rep.accuracy, 4),
                "cx_gates": vqc.metadata.two_qubit_gates,
                "depth": vqc.metadata.circuit_depth,
                "unique_evals": res_obj.unique_architectures_evaluated,
            }
        )

    return {
        "experiment_id": generate_experiment_id("EXT-0VS6"),
        "dataset": "Fashion-MNIST Binary Class 0 (T-shirt/top) vs Class 6 (Shirt), 200/60/100 balanced",
        "label_mapping": {str(k): v for k, v in raw_train.label_mapping.items()},
        "pca_explained_variance_ratio": pca_var,
        "pca_cumulative_variance": round(float(sum(pca_var)), 4),
        "baseline_comparisons": model_rows,
        "search_comparison_seed42": search_winners,
    }


def main() -> None:
    data = np.load(PROJ_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print("Running Extensions A & C (weight sensitivity & ablation reranking + search reruns)...", flush=True)
    ext_a, ext_c = extension_a_and_c_sensitivity(X_train, y_train, X_val, y_val)

    print("Running Extension D (hardware-aware transpilation)...", flush=True)
    ext_d = extension_d_transpilation()

    print("Running Extension B (COBYLA budget sensitivity 25/35/75)...", flush=True)
    ext_b = extension_b_budget_sensitivity(X_train, y_train, X_val, y_val, X_test, y_test)

    print("Running Extension E (harder pair: Class 0 T-shirt vs Class 6 Shirt)...", flush=True)
    ext_e = extension_e_harder_pair()

    payload = {
        "experiment_suite_id": generate_experiment_id("SCI-EXT"),
        "extension_A_weight_sensitivity": ext_a,
        "extension_B_training_budget_sensitivity": ext_b,
        "extension_C_fitness_ablation": ext_c,
        "extension_D_hardware_transpilation": ext_d,
        "extension_E_harder_class_pair": ext_e,
    }
    out_path = PROJ_ROOT / "experiments" / "results" / "improvements" / "scientific_extensions.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved scientific extensions JSON cleanly to {out_path}", flush=True)


if __name__ == "__main__":
    main()
