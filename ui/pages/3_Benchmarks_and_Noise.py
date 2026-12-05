"""Page 3: Model Benchmarks & NISQ Noise Robustness."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components.charts import create_model_comparison_bar, create_noise_degradation_plot
from ui.components.sidebar import render_sidebar
from ui.services.benchmark_service import BenchmarkService
from ui.services.circuit_service import CircuitService
from ui.services.noise_service import NoiseService
from ui.utils.formatting import format_parameters, format_percentage, format_time
from ui.utils.state import init_session_state

st.set_page_config(page_title="Benchmarks & Noise | QAO", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_session_state()
render_sidebar()

st.markdown(
    """
    <div class="page-header">
        <span class="page-eyebrow">3 · Evaluation &amp; Robustness</span>
        <h1 class="page-title">Model Benchmarks &amp; Noise Analysis</h1>
        <p class="page-subtitle">
            Compare classical baselines and VQC variants under standardized training (maxiter=35) and Qiskit Aer noise tiers.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_bench, tab_noise = st.tabs(["Standardized Model Benchmarks", "Simulated Noise Robustness"])

with tab_bench:
    records = BenchmarkService.get_records()
    if not records:
        st.warning("No benchmark comparison records found.")
    else:
        st.markdown(
            """
            <div class="warning-callout">
                <strong>Key Takeaway:</strong> Classical SVMs solve the 4-PCA 0-vs-9 split at 100%. The search-selected VQC (<code>arch_4169ee9360</code>) cuts CX gates by <strong>83.33%</strong> (6 → 1) vs. Standard VQC at a 5-point test cost (95% → 90%), while Fixed Shallow VQC reaches 99% (3 CX).
            </div>
            """,
            unsafe_allow_html=True,
        )

        rows = [
            {
                "Model": str(r.get("model_name")),
                "Params": format_parameters(r.get("num_parameters")),
                "Depth": str(r.get("circuit_depth")) if r.get("circuit_depth") is not None else "—",
                "CX Gates": str(r.get("two_qubit_gates")) if r.get("two_qubit_gates") is not None else "—",
                "Val Acc": format_percentage(r.get("val_accuracy")),
                "Test Acc": format_percentage(r.get("test_accuracy")),
                "Train Time": format_time(r.get("training_time_seconds")),
            }
            for r in records
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(create_model_comparison_bar(records), use_container_width=True)
        with c2:
            q_records = [r for r in records if r.get("circuit_depth") is not None]
            if q_records:
                fig_res = go.Figure()
                q_names = [r["model_name"] for r in q_records]
                fig_res.add_trace(go.Bar(x=q_names, y=[r["circuit_depth"] for r in q_records], name="Depth", marker={"color": "#2563EB"}))
                fig_res.add_trace(go.Bar(x=q_names, y=[r["two_qubit_gates"] for r in q_records], name="CX Gates", marker={"color": "#0D9488"}))
                fig_res.update_layout(
                    title={"text": "Quantum Circuit Depth vs. Two-Qubit CX Gates", "font": {"size": 14, "color": "#0F172A"}, "x": 0.01},
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    font={"color": "#475569", "size": 11},
                    barmode="group",
                    margin={"l": 45, "r": 15, "t": 45, "b": 40},
                    yaxis={"gridcolor": "#E2E8F0", "title": "Gate / Depth Count"},
                )
                st.plotly_chart(fig_res, use_container_width=True)

with tab_noise:
    tiers = NoiseService.get_canonical_tiers()
    tier_cols = st.columns(3)
    for col, (t_name, t_cfg) in zip(tier_cols, tiers.items()):
        with col:
            st.markdown(
                f"""
                <div class="surface-card">
                    <div style="color:#2563EB; font-weight:600; margin-bottom:0.3rem;">{t_name}</div>
                    <div style="font-size:0.8rem; color:#475569; font-family:var(--font-mono);">
                        1Q: {t_cfg.single_qubit_error*100:.2f}% · 2Q: {t_cfg.two_qubit_error*100:.2f}% · Readout: {t_cfg.measurement_error*100:.2f}% ({t_cfg.shots:,} shots)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    saved_noise = NoiseService.load_saved_results()
    if saved_noise:
        c_chart, c_tbl = st.columns([1.2, 1])
        with c_chart:
            st.plotly_chart(create_noise_degradation_plot(saved_noise), use_container_width=True)
        with c_tbl:
            noise_rows = []
            for key, label in [("baseline", "Standard VQC (6 CX)"), ("optimized", "Selected (1 CX)")]:
                for r in saved_noise.get("benchmarks", {}).get(key, []):
                    noise_rows.append({
                        "Model": label,
                        "Tier": str(r["noise_config"]["name"]),
                        "Ideal": format_percentage(r["ideal_metrics"]["accuracy"]),
                        "Noisy": format_percentage(r["noisy_metrics"]["accuracy"]),
                        "Retention": format_percentage(r["relative_accuracy_retention"]),
                    })
            if noise_rows:
                st.markdown("**Aer Density-Matrix Results (`EXP-NOISE-20261120`)**")
                st.dataframe(pd.DataFrame(noise_rows), use_container_width=True, hide_index=True)

    with st.expander("Run Live Noise Check (Optional)"):
        lc1, lc2, lc3 = st.columns(3)
        arch_options = CircuitService.get_canonical_architectures()
        with lc1:
            chosen_name = st.selectbox("Architecture", list(arch_options.keys()))
        with lc2:
            chosen_tier = st.selectbox("Noise Tier", list(tiers.keys()))
        with lc3:
            eval_maxiter = st.slider("COBYLA maxiter", 10, 35, 20, 5)
        if st.button("Execute Noise Simulation", type="primary"):
            with st.spinner("Running Aer density-matrix simulation..."):
                rep = NoiseService.evaluate_architecture_noise(arch_options[chosen_name], tiers[chosen_tier], maxiter=eval_maxiter)
                m1, m2, m3 = st.columns(3)
                m1.metric("Ideal Acc", format_percentage(rep.ideal_metrics.accuracy))
                m2.metric("Noisy Acc", format_percentage(rep.noisy_metrics.accuracy))
                m3.metric("Retention", format_percentage(rep.relative_accuracy_retention))
