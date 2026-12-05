"""Page 4: Persisted Experiments Archive & Mathematical Summary."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from ui.components.sidebar import render_sidebar
from ui.services.experiment_service import ExperimentService
from ui.utils.formatting import format_percentage, format_time
from ui.utils.state import init_session_state

st.set_page_config(page_title="Experiments & Formulas | QAO", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_session_state()
render_sidebar()

st.markdown(
    """
    <div class="page-header">
        <span class="page-eyebrow">4 · Reproducibility &amp; Audit</span>
        <h1 class="page-title">Experiment Archive &amp; Core Formulations</h1>
        <p class="page-subtitle">
            Inspect saved experiment JSON artifacts, export summary tables, and reference exact mathematical definitions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_hist, tab_math = st.tabs(["Saved Experiment Runs", "Formulas & System Info"])

with tab_hist:
    experiments = ExperimentService.list_saved_experiments()
    if not experiments:
        st.info("No saved experiment files found in `experiments/results/`.")
    else:
        col_f, col_dl = st.columns([3, 1])
        with col_f:
            categories = ["All"] + sorted(list({e["category"] for e in experiments}))
            selected_cat = st.selectbox("Category Filter", categories)
        filtered = experiments if selected_cat == "All" else [e for e in experiments if e["category"] == selected_cat]
        with col_dl:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                "Export CSV",
                data=ExperimentService.export_records_to_csv(filtered),
                file_name="quantum_experiments_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )

        rows = [
            {
                "Experiment ID": str(e["experiment_id"]),
                "Title": str(e["title"]),
                "Category": str(e["category"]),
                "Val Acc": format_percentage(e["val_accuracy"]),
                "Test Acc": format_percentage(e["test_accuracy"]),
                "Depth": str(e["circuit_depth"]) if e["circuit_depth"] is not None else "—",
                "Runtime": format_time(e["runtime_seconds"]),
            }
            for e in filtered
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        exp_map = {e["experiment_id"]: e for e in filtered}
        chosen_id = st.selectbox("Inspect Raw JSON Artifact", list(exp_map.keys()))
        if chosen_id:
            payload = ExperimentService.load_raw_experiment_file(exp_map[chosen_id]["file_path"])
            st.download_button("Download Raw JSON", data=json.dumps(payload, indent=2), file_name=f"{chosen_id}.json", mime="application/json")
            with st.expander("View JSON Payload", expanded=False):
                st.json(payload)

with tab_math:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="surface-card">
                <h4 style="margin-top:0;">Multi-Objective Fitness Objective</h4>
                <p style="font-size:0.88rem;">Scalarized validation objective minimized over circuit architecture <em>A</em>:</p>
                <p style="font-family:var(--font-mono); font-size:0.88rem; color:#0F172A;">
                    F(A) = 0.50 &middot; P(A) &minus; 0.30 &middot; C(A) + 0.20 &middot; R(A)
                </p>
                <ul style="font-size:0.85rem; margin-bottom:0;">
                    <li><strong>P(A):</strong> Validation classification accuracy (60 samples).</li>
                    <li><strong>C(A):</strong> <code>0.5 &times; [min(depth/50, 1) + min(CX/30, 1)]</code>.</li>
                    <li><strong>R(A):</strong> Clipped <code>[0, 1]</code> noisy-to-ideal Aer validation accuracy ratio.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="surface-card">
                <h4 style="margin-top:0;">Execution Environment</h4>
                <ul style="font-size:0.85rem; margin-bottom:0;">
                    <li><strong>Python:</strong> <code>{platform.python_version()}</code></li>
                    <li><strong>Streamlit:</strong> <code>{st.__version__}</code></li>
                    <li><strong>Dataset:</strong> Fashion-MNIST Classes 0 &amp; 9 (<code>200/60/100</code>)</li>
                    <li><strong>Quantum Backend:</strong> Qiskit 1.4.2 + Aer 0.16.4 (1,024 shots)</li>
                    <li><strong>CLI Verification:</strong> <code>pytest tests/ -v</code> (178 passed)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
