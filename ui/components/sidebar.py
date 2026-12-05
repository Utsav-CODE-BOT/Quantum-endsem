"""Sidebar component for Quantum Architecture Optimizer dashboard."""

from __future__ import annotations

import qiskit
import qiskit_aer
import streamlit as st

from src.utils.config_loader import get_project_root
from ui.services.search_service import SearchService


def render_sidebar() -> None:
    """Render clean enterprise navigation and runtime status sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.35rem 0 1rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 1rem;">
                <div style="font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #2563EB;">
                    Team 21 · 23AID303
                </div>
                <div style="margin: 0.25rem 0 0 0; color: #0F172A; font-size: 1.08rem; font-weight: 700; letter-spacing: -0.02em;">
                    Quantum Arch Optimizer
                </div>
                <div style="font-size: 0.78rem; color: #64748B; font-weight: 400; margin-top: 0.15rem;">
                    Resource-Aware VQC Workspace
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Runtime & Dataset Availability
        is_searching = SearchService.is_running()
        data_file = get_project_root() / "data" / "processed" / "fashion_mnist_quantum_ready.npz"
        data_ready = data_file.exists()

        if is_searching:
            status_html = '<span class="status-badge active"><span class="status-dot active"></span>Search Running</span>'
        elif data_ready:
            status_html = '<span class="status-badge ready"><span class="status-dot ready"></span>Ready · Dataset Loaded</span>'
        else:
            status_html = '<span class="status-badge standby"><span class="status-dot warning"></span>Standby · Data Missing</span>'

        qiskit_ver = getattr(qiskit, "__version__", "1.4.2")
        aer_ver = getattr(qiskit_aer, "__version__", "0.16.4")

        st.markdown(
            f"""
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.75rem 0.85rem; margin-bottom: 1rem; box-shadow: 0 1px 2px rgba(15,23,42,0.03);">
                <div style="font-size: 0.68rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;">Runtime Environment</div>
                <div style="margin-top: 0.4rem;">{status_html}</div>
                <div style="font-size: 0.75rem; color: #475569; margin-top: 0.45rem; font-family: var(--font-mono);">
                    Qiskit {qiskit_ver} · Aer {aer_ver}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="font-size: 0.74rem; color: #64748B; line-height: 1.55; padding-top: 0.75rem; border-top: 1px solid #E2E8F0;">
                <div style="font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: #64748B; margin-bottom: 0.35rem;">Benchmark Scope</div>
                <div><strong style="color:#334155;">Dataset:</strong> Fashion-MNIST (0 vs 9)</div>
                <div><strong style="color:#334155;">Features:</strong> Train-fit PCA (k=4)</div>
                <div><strong style="color:#334155;">Backend:</strong> Aer Density Matrix</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
