"""Page 2: Quantum Circuit Builder & Evolutionary Architecture Search."""

from __future__ import annotations

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.quantum.architecture_schema import ArchitectureConfig
from ui.components.charts import create_fitness_convergence_plot
from ui.components.circuit_viewer import render_circuit_component
from ui.components.sidebar import render_sidebar
from ui.services.circuit_service import CircuitService
from ui.services.search_service import SearchService
from ui.utils.formatting import format_percentage
from ui.utils.state import init_session_state
from ui.utils.validation import validate_architecture_params, validate_fitness_weights

st.set_page_config(page_title="Circuit & Search | QAO", layout="wide")

css_path = Path(__file__).resolve().parent.parent / "styles" / "theme.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_session_state()
render_sidebar()

st.markdown(
    """
    <div class="page-header">
        <span class="page-eyebrow">2 · Architecture &amp; Search</span>
        <h1 class="page-title">Quantum Circuit Builder &amp; Evolutionary Search</h1>
        <p class="page-subtitle">
            Inspect how discrete circuit genes compile in Qiskit and how multi-objective search selects low-CX candidates.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_circuit, tab_search = st.tabs(["Quantum Circuit Lab", "Evolutionary Search Results"])

with tab_circuit:
    canon_archs = CircuitService.get_canonical_architectures()
    cols_btn = st.columns(len(canon_archs))
    for col, (name, cfg) in zip(cols_btn, canon_archs.items()):
        with col:
            if st.button(name, key=f"preset_{name}", use_container_width=True):
                st.session_state["selected_architecture"] = cfg

    current_cfg = st.session_state.get("selected_architecture") or canon_archs["Search-Optimized (arch_6327d7bcb8)"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        qubits = st.selectbox("Qubits", [2, 4, 6, 8], index=[2, 4, 6, 8].index(current_cfg.num_qubits) if current_cfg.num_qubits in [2, 4, 6, 8] else 1)
        layers = st.slider("Ansatz Layers", 1, 5, min(5, current_cfg.num_layers))
    with c2:
        rotations = st.multiselect("Rotation Gates", ["rx", "ry", "rz"], default=list(current_cfg.rotation_gates) or ["ry"])
    with c3:
        ent_type = st.selectbox("Entanglement", ["linear", "circular", "pairwise", "none"], index=["linear", "circular", "pairwise", "none"].index(current_cfg.entanglement_type) if current_cfg.entanglement_type in ["linear", "circular", "pairwise", "none"] else 0)
    with c4:
        ent_freq = st.slider("Entanglement Freq", 1, 2, min(2, current_cfg.entanglement_freq))
        feat_rot = st.selectbox("Encoding Gate", ["ry", "rx", "rz"], index=["ry", "rx", "rz"].index(current_cfg.feature_rotation) if current_cfg.feature_rotation in ["ry", "rx", "rz"] else 0)

    is_valid, err_msg = validate_architecture_params(qubits, layers, rotations, ent_type, ent_freq)
    if not is_valid:
        st.error(err_msg)
    else:
        arch_config = ArchitectureConfig(
            num_qubits=qubits,
            num_layers=layers,
            rotation_gates=tuple(rotations),
            entanglement_type=ent_type,
            entanglement_freq=ent_freq,
            feature_rotation=feat_rot,
            measurement_strategy="parity",
        )
        circuit, metadata = CircuitService.compile_from_config(arch_config)
        st.markdown(f"<div class='meta-pill' style='margin:0.5rem 0 0.75rem 0;'>Architecture ID: <strong>{arch_config.arch_id}</strong></div>", unsafe_allow_html=True)
        render_circuit_component(circuit, metadata, key_prefix="lab")

with tab_search:
    status = SearchService.get_status()
    if status["status"] in ("running", "cancelling"):
        current_g, total_g = status["current_generation"], status["total_generations"]
        st.progress(min(1.0, current_g / max(1, total_g)), text=f"Generation {current_g}/{total_g}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Best Fitness", f"{status['best_fitness']:.4f}")
        m2.metric("Best Val Acc", format_percentage(status["best_val_accuracy"]))
        m3.metric("Evaluated", status["num_evaluated_candidates"])
        if st.button("Cancel Search"):
            SearchService.cancel_search()
        time.sleep(2)
        st.rerun()
    else:
        saved_hist = SearchService.load_saved_history()
        saved_best = SearchService.load_saved_best_architecture()
        best_meta = saved_best.get("circuit_metadata", {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected Architecture", saved_best.get("arch_id", "arch_4169ee9360"))
        m2.metric("Validation Accuracy", format_percentage(saved_best.get("val_metrics", {}).get("accuracy")))
        m3.metric("Depth / CX Gates", f"{best_meta.get('circuit_depth', 10)} / {best_meta.get('two_qubit_gates', 1)} CX")
        m4.metric("Trainable Parameters", str(best_meta.get("num_trainable_parameters", 32)))

        st.markdown(
            """
            <div class="research-callout">
                <strong>Selection Discipline:</strong> Candidates are ranked solely on validation fitness <code>F(A) = 0.50·Acc − 0.30·Comp + 0.20·Rob</code>; the 100 test labels remain untouched during search.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_chart, col_tbl = st.columns([1.3, 1])
        gen_records = saved_hist.get("generation_history", [])
        with col_chart:
            if gen_records:
                st.plotly_chart(create_fitness_convergence_plot(gen_records), use_container_width=True)
        with col_tbl:
            eval_list = [
                {"Gen": str(g.get("generation")), "Arch ID": str(cid), "Fitness": round(cfit, 4)}
                for g in gen_records
                for cid, cfit in zip(g.get("candidate_ids", []), g.get("candidate_fitnesses", []))
            ]
            if eval_list:
                st.markdown("**Evaluated Candidates**")
                st.dataframe(pd.DataFrame(eval_list), use_container_width=True, hide_index=True)

        with st.expander("Run Interactive Custom Search (Optional)"):
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                pop_size = st.number_input("Population", 2, 8, 4)
                generations = st.number_input("Generations", 1, 4, 2)
                maxiter = st.number_input("COBYLA maxiter", 10, 50, 25, step=5)
            with sc2:
                w_perf = st.slider("Performance Weight", 0.0, 1.0, 0.50, 0.05)
                w_comp = st.slider("Complexity Weight", 0.0, 1.0, 0.30, 0.05)
                w_rob = st.slider("Robustness Weight", 0.0, 1.0, 0.20, 0.05)
            with sc3:
                seed = st.number_input("Seed", value=42, step=1)
                valid_w, w_err = validate_fitness_weights(w_perf, w_comp, w_rob)
                if not valid_w:
                    st.warning(w_err)
                if st.button("Start Search", type="primary", use_container_width=True, disabled=not valid_w):
                    if SearchService.start_search(pop_size=pop_size, generations=generations, maxiter=maxiter, w_perf=w_perf, w_comp=w_comp, w_rob=w_rob, random_seed=seed):
                        st.rerun()
