"""Page 1: Dataset Splits, Zero-Leakage PCA & Angle Encoding."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui.components.charts import create_class_distribution_bar, create_pca_variance_plot
from ui.components.sidebar import render_sidebar
from ui.services.dataset_service import DatasetService
from ui.utils.state import init_session_state

st.set_page_config(page_title="Dataset & Preprocessing | QAO", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_session_state()
render_sidebar()

st.markdown(
    """
    <div class="page-header">
        <span class="page-eyebrow">1 · Data Preparation</span>
        <h1 class="page-title">Dataset &amp; Zero-Leakage Preprocessing</h1>
        <p class="page-subtitle">
            360 balanced Fashion-MNIST images (Class 0: T-shirt vs. Class 9: Ankle boot) reduced via training-fit PCA into 4 rotation angles.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

summary = DatasetService.get_dataset_summary()

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Total Samples", f"{summary['total_preprocessed']:,}")
with c2:
    st.metric("Train / Val / Test", f"{summary['train_samples']} / {summary['val_samples']} / {summary['test_samples']}")
with c3:
    st.metric("PCA Components", f"{summary['num_pca_components']} features")
with c4:
    st.metric("Cumulative Variance", f"{summary['cumulative_variance'] * 100:.2f}%")

st.markdown(
    """
    <div class="research-callout">
        <strong>Zero-Leakage Protocol:</strong> Both PCA and MinMax scaling to [0, π] are fitted strictly on the 200 training samples and reused unchanged for validation and testing.
    </div>
    """,
    unsafe_allow_html=True,
)

# Interactive 4-stage pipeline inspector
st.subheader("Interactive Sample Transformation")
ctrl1, ctrl2, ctrl3 = st.columns([1, 2, 1])
with ctrl1:
    split_choice = st.selectbox("Split", ["train", "test"])
with ctrl2:
    max_idx = 199 if split_choice == "train" else 99
    sample_index = st.slider("Sample Index", 0, max_idx, 0, 1)
with ctrl3:
    insp = DatasetService.inspect_sample_pipeline(sample_idx=sample_index, split=split_choice)
    st.markdown(f"<div style='padding-top:1.8rem;'><strong>Class:</strong> {insp['class_name']} (label <code>{insp['original_label']}</code>)</div>", unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown("**1. Raw Image (28×28)**")
    fig_raw, ax_raw = plt.subplots(figsize=(2.4, 2.4), dpi=100)
    ax_raw.imshow(insp["raw_image"], cmap="gray_r")
    ax_raw.axis("off")
    fig_raw.patch.set_facecolor("#FFFFFF")
    st.pyplot(fig_raw, use_container_width=True)
with s2:
    st.markdown("**2. Flattened Vector [0, 1]**")
    fig_norm = go.Figure(go.Scatter(y=insp["normalized_flat"], mode="lines", line={"color": "#2563EB", "width": 1.2}))
    fig_norm.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", margin={"l": 20, "r": 10, "t": 12, "b": 20}, height=175, xaxis={"showticklabels": False}, yaxis={"range": [0, 1]})
    st.plotly_chart(fig_norm, use_container_width=True)
with s3:
    st.markdown("**3. PCA Components (k=4)**")
    fig_pca = go.Figure(go.Bar(x=[f"PC{i+1}" for i in range(4)], y=insp["pca_features"], marker={"color": "#475569"}))
    fig_pca.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", margin={"l": 20, "r": 10, "t": 12, "b": 20}, height=175)
    st.plotly_chart(fig_pca, use_container_width=True)
with s4:
    st.markdown("**4. Ry Angles [0, π]**")
    angles = insp["scaled_angles"]
    fig_ang = go.Figure(go.Bar(x=[f"q{i}" for i in range(4)], y=angles, marker={"color": "#0D9488"}, text=[f"{a:.2f}" for a in angles], textposition="auto"))
    fig_ang.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", margin={"l": 20, "r": 10, "t": 12, "b": 20}, height=175, yaxis={"range": [0, np.pi + 0.25]})
    st.plotly_chart(fig_ang, use_container_width=True)

st.markdown("---")
col_d1, col_d2 = st.columns(2)
with col_d1:
    data = DatasetService.get_quantum_ready_data()
    y_train = data["y_train"]
    counts = {"Class 0 (T-shirt/top)": int(np.sum(y_train == 0)), "Class 9 (Ankle boot)": int(np.sum(y_train == 1))}
    st.plotly_chart(create_class_distribution_bar(counts), use_container_width=True)
with col_d2:
    explained_ratios = summary.get("explained_variance_ratio", [])
    if explained_ratios:
        st.plotly_chart(create_pca_variance_plot(explained_ratios), use_container_width=True)
