"""Main Application Entry Point: Quantum Architecture Optimizer Research Platform."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from ui.components.metric_cards import render_metric_card
from ui.components.sidebar import render_sidebar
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

# Apply global light theme stylesheet
css_path = Path(__file__).resolve().parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize global state and render sidebar
init_session_state()
render_sidebar()

# Clean Header
st.markdown(
    """
    <div class="page-header">
        <span class="page-eyebrow">23AID303 · Team 21 Research Workspace</span>
        <h1 class="page-title">Quantum Architecture Optimizer</h1>
        <p class="page-subtitle">
            Resource-aware evolutionary architecture search and controlled classical-quantum benchmarking
            for 4-qubit Variational Quantum Classifiers on Fashion-MNIST.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# System Health & Research Highlights
best_arch = SearchService.load_saved_best_architecture()
noise_data = NoiseService.load_saved_results()
base_path = ExperimentService.get_results_dir() / "baseline_vqc_results.json"
base_exp = ExperimentService.load_raw_experiment_file(str(base_path)) if base_path.exists() else {}

# 1. Test Accuracy
opt_test_acc = best_arch.get("test_metrics", {}).get("accuracy")
base_test_acc = base_exp.get("test_metrics", {}).get("accuracy")
if opt_test_acc is not None:
    val_acc_str = format_percentage(opt_test_acc)
    delta_acc = f"Standard VQC: {format_percentage(base_test_acc)}" if base_test_acc is not None else "Standardized benchmark"
else:
    val_acc_str = "N/A"
    delta_acc = "Run pipeline to populate"

# 2. Circuit Depth Comparison
opt_depth = best_arch.get("circuit_metadata", {}).get("circuit_depth")
base_depth = base_exp.get("circuit_metadata", {}).get("circuit_depth")
if opt_depth is not None and base_depth is not None and base_depth > 0:
    delta_pct = ((opt_depth - base_depth) / base_depth) * 100
    val_depth_str = f"{delta_pct:+.1f}%"
    delta_depth = f"{base_depth} → {opt_depth} circuit depth"
elif opt_depth is not None:
    val_depth_str = f"Depth {opt_depth}"
    delta_depth = "Selected candidate"
else:
    val_depth_str = "N/A"
    delta_depth = "Run pipeline to populate"

# 3. Two-Qubit CX Gates
opt_2q = best_arch.get("circuit_metadata", {}).get("two_qubit_gates")
if opt_2q is not None:
    val_2q_str = f"{opt_2q} Gates"
    delta_2q = "Zero 2-qubit noise penalty" if opt_2q == 0 else f"{opt_2q} entangling CX gate" + ("" if opt_2q == 1 else "s")
else:
    val_2q_str = "N/A"
    delta_2q = "Run pipeline to populate"

# 4. Noise Robustness (High Noise Retention)
high_noise_retention = None
if "benchmarks" in noise_data and "optimized" in noise_data["benchmarks"]:
    for b in noise_data["benchmarks"]["optimized"]:
        if b.get("noise_config", {}).get("name") == "High_Noise":
            high_noise_retention = b.get("relative_accuracy_retention")
            break

if high_noise_retention is not None:
    val_noise_str = format_percentage(high_noise_retention)
    delta_noise = "Retention under High Aer Noise"
else:
    val_noise_str = "N/A"
    delta_noise = "No noise benchmark run"

col1, col2, col3, col4 = st.columns(4)

with col1:
    render_metric_card(
        title="Optimized Test Accuracy",
        value=val_acc_str,
        delta=delta_acc,
        delta_type="neutral",
    )
with col2:
    render_metric_card(
        title="Circuit Depth Change",
        value=val_depth_str,
        delta=delta_depth,
        delta_type="positive",
    )
with col3:
    render_metric_card(
        title="CX Entanglement Gates",
        value=val_2q_str,
        delta=delta_2q,
        delta_type="positive",
    )
with col4:
    render_metric_card(
        title="Aer Noise Retention",
        value=val_noise_str,
        delta=delta_noise,
        delta_type="positive",
    )

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# Module Navigation Grid
st.markdown(
    '<div class="section-header-row"><h3 class="section-title">Research Modules</h3></div>',
    unsafe_allow_html=True,
)

modules = [
    {
        "title": "1. Overview Dashboard",
        "page": "pages/1_Overview.py",
        "desc": "Executive telemetry featuring KPIs, evolutionary convergence, resource-accuracy tradeoffs, and noise profiles.",
        "badge": "Core Dashboard",
    },
    {
        "title": "2. Dataset Explorer",
        "page": "pages/2_Dataset_Explorer.py",
        "desc": "Inspect Fashion-MNIST splits, training-only PCA compression, angle encoding [0, π], and variance explained.",
        "badge": "Zero Leakage",
    },
    {
        "title": "3. Quantum Circuit Lab",
        "page": "pages/3_Quantum_Circuit_Lab.py",
        "desc": "Configure parameterized 4-qubit VQC circuits, compile with Qiskit, and export clean PNG or text diagrams.",
        "badge": "Qiskit Compiler",
    },
    {
        "title": "4. Architecture Search",
        "page": "pages/4_Architecture_Search.py",
        "desc": "Configure weights, run or monitor evolutionary VQC search, and audit validation-only candidate scores.",
        "badge": "Multi-Objective",
    },
    {
        "title": "5. Noise Analysis",
        "page": "pages/5_Noise_Analysis.py",
        "desc": "Benchmark circuits under depolarizing and readout error regimes via the Qiskit Aer density-matrix simulator.",
        "badge": "Qiskit Aer",
    },
    {
        "title": "6. Model Benchmarking",
        "page": "pages/6_Model_Benchmarking.py",
        "desc": "Compare Linear/RBF SVMs, Classical MLP, and shallow/standard/deep VQCs on identical 4-PCA test splits.",
        "badge": "Benchmarks",
    },
    {
        "title": "7. Experiment History",
        "page": "pages/7_Experiment_History.py",
        "desc": "Filter persisted experiment logs, audit full JSON payloads, and export summary comparison tables to CSV.",
        "badge": "Audit Trail",
    },
    {
        "title": "8. Documentation",
        "page": "pages/8_Documentation.py",
        "desc": "Browse system architecture, methodology specs, experimental protocols, ADRs, and full research reports.",
        "badge": "Reference",
    },
]

for r in range(0, len(modules), 2):
    row_cols = st.columns(2)
    for c in range(2):
        if r + c < len(modules):
            mod = modules[r + c]
            with row_cols[c]:
                st.markdown(
                    f"""
                    <div class="module-card">
                        <div class="module-card-header">
                            <span class="module-card-title">{mod['title']}</span>
                            <span class="module-card-tag">{mod['badge']}</span>
                        </div>
                        <p class="module-card-desc">{mod['desc']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Open {mod['title']}", key=f"btn_{mod['page']}", use_container_width=True):
                    st.switch_page(mod["page"])

st.markdown(
    """
    <div class="app-footer">
        Quantum Architecture Optimizer &bull; Self-Adaptive VQC Research Platform &bull; Built with Streamlit, Plotly & Qiskit
    </div>
    """,
    unsafe_allow_html=True,
)
