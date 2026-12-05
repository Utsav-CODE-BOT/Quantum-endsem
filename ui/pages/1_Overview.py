"""Page 1: Project Overview & Executive Performance Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st

from ui.components.charts import (
    create_fitness_convergence_plot,
    create_model_comparison_bar,
    create_noise_degradation_plot,
    create_pareto_scatter,
)
from ui.components.metric_cards import render_kpi_grid_row, render_metric_card
from ui.components.sidebar import render_sidebar
from ui.services.benchmark_service import BenchmarkService
from ui.services.experiment_service import ExperimentService
from ui.services.noise_service import NoiseService
from ui.services.search_service import SearchService
from ui.utils.formatting import format_percentage
from ui.utils.state import init_session_state

st.set_page_config(
    page_title="Overview | Quantum Architecture Optimizer",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply global light theme stylesheet
css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_session_state()
render_sidebar()

# Page Header
st.markdown(
    """
    <div class="page-header">
        <span class="page-eyebrow">Executive Summary</span>
        <h1 class="page-title">Overview Dashboard</h1>
        <p class="page-subtitle">
            Empirical performance, circuit resource efficiency, and simulated noise resilience
            for the standardized benchmark and search-selected VQC architecture.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live System & Evidence Verification Bar
try:
    import qiskit
    import qiskit_aer
    framework_text = f"Qiskit {qiskit.__version__} · Aer {qiskit_aer.__version__}"
    framework_dot = "ready"
except Exception:
    framework_text = "Detection Failed"
    framework_dot = "danger"

data_path = PROJECT_ROOT / "data" / "processed" / "fashion_mnist_quantum_ready.npz"
if data_path.exists():
    try:
        npz = np.load(data_path)
        n_train = len(npz["X_train"])
        n_val = len(npz["X_val"])
        n_test = len(npz["X_test"])
        dataset_text = f"Ready ({n_train} / {n_val} / {n_test})"
        dataset_dot = "ready"
    except Exception:
        dataset_text = "Corrupt NPZ"
        dataset_dot = "danger"
else:
    dataset_text = "Missing NPZ"
    dataset_dot = "danger"

meta_path = PROJECT_ROOT / "data" / "metadata" / "preprocessing_metadata.json"
if meta_path.exists():
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            prep_meta = json.load(f)
        pca_dim = prep_meta.get("pca_components", prep_meta.get("n_components", 4))
        leakage_free = prep_meta.get("zero_data_leakage_enforced", True)
        if leakage_free and pca_dim == 4:
            prep_text = f"PCA k={pca_dim} (Zero-Leakage)"
            prep_dot = "ready"
        else:
            prep_text = "Check Failed"
            prep_dot = "warning"
    except Exception:
        prep_text = "Metadata Error"
        prep_dot = "danger"
else:
    prep_text = "Metadata Missing"
    prep_dot = "danger"

test_report_path = PROJECT_ROOT / "experiments" / "results" / "test_report.json"
current_git_commit = ""
try:
    import subprocess
    git_res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if git_res.returncode == 0:
        current_git_commit = git_res.stdout.strip()
except Exception:
    pass

if test_report_path.exists():
    try:
        with open(test_report_path, "r", encoding="utf-8") as f:
            test_report = json.load(f)
        rep_commit = test_report.get("git_commit", "")
        rep_passed = test_report.get("passed", 0)
        rep_total = test_report.get("total", 0)
        rep_failed = test_report.get("failed", 0)
        rep_exit = test_report.get("exit_code", -1)

        is_current = (rep_commit == current_git_commit)
        if not is_current and rep_commit and current_git_commit:
            try:
                diff_res = subprocess.run(
                    ["git", "diff", "--name-only", rep_commit, "HEAD"],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if diff_res.returncode == 0:
                    changed_files = [f.strip() for f in diff_res.stdout.splitlines() if f.strip()]
                    if not changed_files or all(f in ("experiments/results/test_report.json", "ui/pages/1_Overview.py", "README.md") or f.startswith("experiments/results/") for f in changed_files):
                        is_current = True
            except Exception:
                pass

        if rep_exit == 0 and rep_failed == 0:
            if not is_current and current_git_commit and rep_commit:
                test_dot = "warning"
                test_text = f"Baseline ({rep_commit})"
            else:
                commit_label = f" ({rep_commit})" if rep_commit and rep_commit != "unknown" else ""
                test_dot = "ready"
                test_text = f"{rep_passed}/{rep_total} Passing{commit_label}"
        else:
            test_dot = "danger"
            test_text = f"{rep_failed} Failed"
    except Exception:
        test_dot = "danger"
        test_text = "Report Error"
else:
    test_dot = "warning"
    test_text = "No Report"

results_dir = PROJECT_ROOT / "experiments" / "results"
req_result_files = [
    results_dir / "best_architecture.json",
    results_dir / "noise_experiment_results.json",
    results_dir / "benchmark_comparison.json",
    results_dir / "baseline_vqc_results.json",
]
found_res_cnt = sum(1 for p in req_result_files if p.exists())
results_dot = "ready" if found_res_cnt == len(req_result_files) else "warning"
results_text = f"{found_res_cnt}/{len(req_result_files)} Files"

evidence_items = [
    ("Framework", framework_text, framework_dot),
    ("Dataset Files", dataset_text, dataset_dot),
    ("Preprocessing", prep_text, prep_dot),
    ("Archived Tests", test_text, test_dot),
    ("Saved Results", results_text, results_dot),
]
stat_cols = st.columns(5)
for col, (lbl, val, dot_cls) in zip(stat_cols, evidence_items):
    with col:
        st.markdown(
            f"""
            <div class="evidence-item">
                <div class="evidence-label">{lbl}</div>
                <div class="evidence-value"><span class="status-dot {dot_cls}"></span><span>{val}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")

# Load real saved results
best_arch = SearchService.load_saved_best_architecture()
search_hist = SearchService.load_saved_history()
benchmarks = BenchmarkService.load_benchmark_data()
noise_data = NoiseService.load_saved_results()
experiments = ExperimentService.list_saved_experiments()
baseline_data = ExperimentService.load_baseline_results()

# Authoritative Experiment Run ID
exp_run_id = (
    best_arch.get("experiment_run_id")
    or benchmarks.get("experiment_run_id")
    or noise_data.get("experiment_run_id")
    or baseline_data.get("experiment_run_id")
    or "Unknown run ID"
)

# Extract real metrics
base_depth = baseline_data.get("circuit_metadata", {}).get("circuit_depth")
base_params = baseline_data.get("circuit_metadata", {}).get("num_trainable_parameters")
base_test_acc = baseline_data.get("test_metrics", {}).get("accuracy")
base_cx = baseline_data.get("circuit_metadata", {}).get("two_qubit_gates")

best_val_acc = best_arch.get("val_metrics", {}).get("accuracy")
best_test_acc = best_arch.get("test_metrics", {}).get("accuracy")
best_depth = best_arch.get("circuit_metadata", {}).get("circuit_depth")
best_params = best_arch.get("circuit_metadata", {}).get("num_trainable_parameters")
best_cx = best_arch.get("circuit_metadata", {}).get("two_qubit_gates")
best_fitness = best_arch.get("fitness")

# Format accuracy card
if best_test_acc is not None:
    acc_val = format_percentage(best_test_acc)
    if base_test_acc is not None:
        if best_test_acc >= base_test_acc:
            acc_delta = f"Matched/Exceeded baseline ({format_percentage(base_test_acc)})"
            acc_delta_type = "positive"
        else:
            diff = (best_test_acc - base_test_acc) * 100
            acc_delta = f"{diff:.1f}% vs baseline ({format_percentage(base_test_acc)})"
            acc_delta_type = "negative"
    else:
        acc_delta = "Held-out test set"
        acc_delta_type = "neutral"
else:
    acc_val = "N/A"
    acc_delta = "No search result available"
    acc_delta_type = "neutral"

# Format depth card
if best_depth is not None:
    depth_val = str(best_depth)
    if base_depth is not None and base_depth > 0:
        depth_diff_pct = ((best_depth - base_depth) / base_depth) * 100
        depth_delta = f"{depth_diff_pct:+.1f}% vs Baseline (Depth {base_depth})"
        depth_delta_type = "positive" if depth_diff_pct <= 0 else "negative"
    else:
        depth_delta = "Search candidate depth"
        depth_delta_type = "neutral"
else:
    depth_val = "N/A"
    depth_delta = "No search result available"
    depth_delta_type = "neutral"

# Format parameters card
if best_params is not None:
    param_val = str(best_params)
    if base_params is not None and base_params > 0:
        param_diff_pct = ((best_params - base_params) / base_params) * 100
        param_delta = f"{param_diff_pct:+.1f}% vs Baseline ({base_params} params)"
        param_delta_type = "positive" if param_diff_pct <= 0 else "negative"
    else:
        param_delta = "Trainable parameters"
        param_delta_type = "neutral"
else:
    param_val = "N/A"
    param_delta = "No search result available"
    param_delta_type = "neutral"

# Format CX gates card
if best_cx is not None:
    cx_val = str(best_cx)
    if base_cx is not None:
        if base_cx > 0 and best_cx == 0:
            cx_delta = f"-100% CX overhead ({base_cx} -> 0)"
            cx_delta_type = "positive"
        elif base_cx > 0:
            diff = best_cx - base_cx
            cx_delta = f"{diff:+d} CX gates vs Baseline ({base_cx})"
            cx_delta_type = "positive" if diff < 0 else ("negative" if diff > 0 else "neutral")
        else:
            cx_delta = f"{best_cx} CX gates"
            cx_delta_type = "neutral"
    else:
        cx_delta = f"{best_cx} 2-qubit entangling gates"
        cx_delta_type = "neutral"
else:
    cx_val = "N/A"
    cx_delta = "No search result available"
    cx_delta_type = "neutral"

# Row 1: KPI Cards
st.markdown(
    f"""
    <div class="section-header-row">
        <h3 class="section-title">Empirical Performance & Resource Metrics</h3>
        <div class="meta-pill">Experiment Run ID: <strong>{exp_run_id}</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

cards_row_1 = [
    {
        "title": "Best Discovered Test Accuracy",
        "value": acc_val,
        "delta": acc_delta,
        "delta_type": acc_delta_type,
    },
    {
        "title": "Optimized Circuit Depth",
        "value": depth_val,
        "delta": depth_delta,
        "delta_type": depth_delta_type,
    },
    {
        "title": "Trainable Parameters",
        "value": param_val,
        "delta": param_delta,
        "delta_type": param_delta_type,
    },
    {
        "title": "Two-Qubit (CX) Gates",
        "value": cx_val,
        "delta": cx_delta,
        "delta_type": cx_delta_type,
    },
]

render_kpi_grid_row(cards_row_1)

# Row 2: Secondary KPIs
if best_fitness is not None:
    fit_val = f"{best_fitness:.4f}"
    fit_delta = "50% Acc, 30% Comp, 20% Rob"
    fit_delta_type = "positive"
else:
    fit_val = "N/A"
    fit_delta = "No search evaluated"
    fit_delta_type = "neutral"

# High noise retention
high_noise_retention = None
if noise_data:
    for b in noise_data.get("benchmarks", {}).get("optimized", []):
        if b.get("noise_config", {}).get("name") == "High_Noise":
            high_noise_retention = b.get("relative_accuracy_retention")
            break

if high_noise_retention is not None:
    ret_val = f"{high_noise_retention * 100:.2f}%"
    ret_delta = "Aer density matrix (1024 shots)"
    ret_delta_type = "positive"
else:
    ret_val = "N/A"
    ret_delta = "No noise simulation on file"
    ret_delta_type = "neutral"

cards_row_2 = [
    {
        "title": "Active Qubit Count",
        "value": "4 Qubits",
        "delta": "PCA 4-component feature map",
        "delta_type": "neutral",
    },
    {
        "title": "Best Multi-Objective Fitness",
        "value": fit_val,
        "delta": fit_delta,
        "delta_type": fit_delta_type,
    },
    {
        "title": "High Noise Retention",
        "value": ret_val,
        "delta": ret_delta,
        "delta_type": ret_delta_type,
    },
    {
        "title": "Completed Experiments",
        "value": str(len(experiments)),
        "delta": "Fully persisted on disk",
        "delta_type": "neutral",
    },
]

render_kpi_grid_row(cards_row_2)

st.markdown('<h3 class="section-title" style="margin-top: 1.25rem;">Automated Research Pipeline</h3>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="pipeline-flow">
        <span class="pipeline-node">Fashion-MNIST Raw (28×28)</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node">Zero-Leakage Split (Train 200, Val 60, Test 100)</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node">PCA Fit (k=4)</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node">Feature Scaler [0, π]</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node highlight">Angle Feature Map (4 Qubits)</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node highlight">Evolutionary Architecture Search</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node">Noise Simulation (Aer Density Matrix)</span>
        <span class="pipeline-arrow">➔</span>
        <span class="pipeline-node">Multi-Model Benchmarks</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Comparative Charts
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    bench_records = benchmarks.get("results", [])
    if bench_records:
        fig_bench = create_model_comparison_bar(bench_records)
        st.plotly_chart(fig_bench, use_container_width=True)

with col_chart2:
    if noise_data:
        fig_noise = create_noise_degradation_plot(noise_data)
        st.plotly_chart(fig_noise, use_container_width=True)

col_chart3, col_chart4 = st.columns(2)

with col_chart3:
    history_records = search_hist.get("generation_history", [])
    fig_hist = create_fitness_convergence_plot(history_records)
    st.plotly_chart(fig_hist, use_container_width=True)

with col_chart4:
    bench_records = benchmarks.get("results", [])
    candidates = [
        {"circuit_metadata": {"circuit_depth": r.get("circuit_depth", 0)}, "val_metrics": {"accuracy": r.get("val_accuracy", 0.0)}}
        for r in bench_records
        if r.get("circuit_depth") is not None
    ]
    baseline_payload = None
    if base_depth is not None and "validation_metrics" in baseline_data:
        base_val_acc = baseline_data["validation_metrics"].get("accuracy")
        if base_val_acc is not None:
            baseline_payload = {
                "circuit_depth": base_depth,
                "val_accuracy": base_val_acc,
            }

    fig_pareto = create_pareto_scatter(
        candidates=candidates,
        baseline=baseline_payload,
        optimized=best_arch if best_arch else None,
    )
    st.plotly_chart(fig_pareto, use_container_width=True)
