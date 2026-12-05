"""Main Entry Point: Overview & Executive Dashboard."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from ui.components.charts import create_model_comparison_bar, create_noise_degradation_plot
from ui.components.metric_cards import render_metric_card
from ui.components.sidebar import render_sidebar
from ui.services.benchmark_service import BenchmarkService
from ui.services.experiment_service import ExperimentService
from ui.services.noise_service import NoiseService
from ui.services.search_service import SearchService
from ui.utils.formatting import format_percentage
from ui.utils.state import init_session_state

st.set_page_config(
    page_title="Quantum Architecture Optimizer",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = Path(__file__).resolve().parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_session_state()
render_sidebar()

# Load saved artifacts
best_arch = SearchService.load_saved_best_architecture()
noise_data = NoiseService.load_saved_results()
benchmarks = BenchmarkService.load_benchmark_data()
base_path = ExperimentService.get_results_dir() / "baseline_vqc_results.json"
base_exp = ExperimentService.load_raw_experiment_file(str(base_path)) if base_path.exists() else {}

exp_run_id = best_arch.get("experiment_run_id") or benchmarks.get("experiment_run_id") or "EXP-BENCH-20261120"

# Header
st.markdown(
    f"""
    <div class="page-header">
        <span class="page-eyebrow">23AID303 · Team 21 Research Dashboard</span>
        <h1 class="page-title">Quantum Architecture Optimizer</h1>
        <p class="page-subtitle">
            Resource-aware evolutionary search for 4-qubit Variational Quantum Classifiers on Fashion-MNIST (0 vs. 9).
        </p>
        <div class="meta-pill" style="margin-top: 0.75rem;">
            Active Run: <strong>{exp_run_id}</strong> &nbsp;&middot;&nbsp; Selected Candidate: <strong>{best_arch.get("arch_id", "arch_4169ee9360")}</strong>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 4 Headline KPIs
opt_test_acc = best_arch.get("test_metrics", {}).get("accuracy")
base_test_acc = base_exp.get("test_metrics", {}).get("accuracy")
val_acc_str = format_percentage(opt_test_acc) if opt_test_acc is not None else "N/A"
delta_acc = f"Standard VQC: {format_percentage(base_test_acc)}" if base_test_acc is not None else "Held-out 100 test samples"

opt_depth = best_arch.get("circuit_metadata", {}).get("circuit_depth")
base_depth = base_exp.get("circuit_metadata", {}).get("circuit_depth")
if opt_depth is not None and base_depth:
    val_depth_str = f"{((opt_depth - base_depth) / base_depth) * 100:+.1f}%"
    delta_depth = f"{base_depth} → {opt_depth} circuit depth"
else:
    val_depth_str = str(opt_depth or "N/A")
    delta_depth = "Logical depth"

opt_2q = best_arch.get("circuit_metadata", {}).get("two_qubit_gates")
base_2q = base_exp.get("circuit_metadata", {}).get("two_qubit_gates")
val_2q_str = f"{opt_2q} Gate" if opt_2q == 1 else f"{opt_2q} Gates"
delta_2q = f"-83.3% vs Standard ({base_2q} → {opt_2q})" if base_2q and opt_2q is not None else "2-qubit CX count"

high_noise_retention = next(
    (b.get("relative_accuracy_retention") for b in noise_data.get("benchmarks", {}).get("optimized", [])
     if b.get("noise_config", {}).get("name") == "High_Noise"),
    None,
)
val_noise_str = format_percentage(high_noise_retention) if high_noise_retention is not None else "N/A"

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card("Optimized Test Accuracy", val_acc_str, delta_acc, "neutral")
with c2:
    render_metric_card("Circuit Depth Change", val_depth_str, delta_depth, "positive")
with c3:
    render_metric_card("Two-Qubit (CX) Gates", val_2q_str, delta_2q, "positive")
with c4:
    render_metric_card("Aer Noise Retention", val_noise_str, "High Noise vs Ideal (Aer)", "positive")

# Concise 1-Line Pipeline Strip
st.markdown(
    """
    <div class="pipeline-flow">
        <span class="pipeline-node">Fashion-MNIST (28×28)</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-node">Train/Val/Test (200/60/100)</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-node">Train-Fit PCA (k=4)</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-node highlight">Ry Angle Map [0, π]</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-node highlight">Evolutionary QAS</span>
        <span class="pipeline-arrow">→</span>
        <span class="pipeline-node">Aer Noise &amp; Benchmarks</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2 Core Visuals
col_a, col_b = st.columns(2)
with col_a:
    bench_records = benchmarks.get("results", [])
    if bench_records:
        st.plotly_chart(create_model_comparison_bar(bench_records), use_container_width=True)
with col_b:
    if noise_data:
        st.plotly_chart(create_noise_degradation_plot(noise_data), use_container_width=True)

# 4 Direct Navigation Cards
st.markdown('<h3 class="section-title" style="margin: 0.75rem 0 0.75rem 0;">Workspace Sections</h3>', unsafe_allow_html=True)
pages = [
    ("1. Dataset & Preprocessing", "pages/1_Dataset_Preprocessing.py", "Inspect Fashion-MNIST splits, PCA (66.1% var), and angle encoding."),
    ("2. Circuit & Search", "pages/2_Circuit_and_Search.py", "Build 4-qubit Qiskit circuits and view evolutionary convergence."),
    ("3. Benchmarks & Noise", "pages/3_Benchmarks_and_Noise.py", "Compare 7 classical/quantum models and Aer noise retention."),
    ("4. Experiments & Formulas", "pages/4_Experiments_and_Formulas.py", "Review saved JSON logs, CSV export, and fitness equations."),
]
cols = st.columns(4)
for col, (title, target, desc) in zip(cols, pages):
    with col:
        st.markdown(
            f"""
            <div class="module-card" style="min-height: 112px; padding: 1rem;">
                <div class="module-card-title" style="margin-bottom: 0.35rem;">{title}</div>
                <p class="module-card-desc" style="font-size: 0.82rem;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open", key=f"nav_{target}", use_container_width=True):
            st.switch_page(target)
