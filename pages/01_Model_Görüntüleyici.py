"""Tab: side-by-side IFC 3D + interactive graph.

Selection flow:
  * The agraph panel returns the clicked node id (a GUID) on every
    interaction. We store it in session state.
  * The IFC 3D panel reads that GUID and highlights the matching
    mesh. From the graph side you can also drag nodes around — they
    settle physics-off after the initial layout converges.
  * A dropdown is also provided so you can reach into either view
    without needing the click event.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.state import (
    get_selected_node, labels_summary, load_sample_for, set_selected_node,
    sidebar_config,
)
from viz.graph_view import interactive_agraph
from viz.ifc3d import build_figure, extract_meshes


@st.cache_data(show_spinner="IFC tessellate ediliyor...")
def _cached_meshes(ifc_path: str, _mtime: float):
    return extract_meshes(ifc_path)


def _mtime_safe(p: str) -> float:
    import os
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0.0


st.set_page_config(page_title="Model Görüntüleyici", layout="wide", page_icon="🧱")
entry = sidebar_config()

st.title("🧱 Model Görüntüleyici")
st.caption("IFC 3D ve graph yan yana — bir tarafa tıkla, diğer taraf vurgulanır.")

if entry is None:
    st.stop()

sample = load_sample_for(entry)
g = sample.graph
violation_guids = {gid for gid, y in sample.y.items() if y == 1}
decoy_guids = sample.decoy_guids

# ---- Selection controls -----------------------------------------------------
node_ids = list(g.nodes)
labels_for_select = {
    nid: (
        (g.nodes[nid].get("ifc_type", "?")[3:] or "?")
        + " · "
        + (((g.nodes[nid].get("attributes") or {}).get("Name")) or nid[:8])
    )
    for nid in node_ids
}

current = get_selected_node()
if current not in labels_for_select:
    current = None

col_sel, col_ovr = st.columns([3, 2])
with col_sel:
    pick = st.selectbox(
        "Eleman seç (veya soldaki graph'a tıkla)",
        options=[None] + node_ids,
        index=(node_ids.index(current) + 1) if current else 0,
        format_func=lambda v: "— hiçbiri —" if v is None else labels_for_select.get(v, v),
        key="model_view_pick",
    )
    if pick != current:
        set_selected_node(pick)
        current = pick

with col_ovr:
    overlay = st.multiselect(
        "Vurgu katmanları",
        options=["İhlaller", "Decoys"],
        default=["İhlaller", "Decoys"],
    )

vio_show = violation_guids if "İhlaller" in overlay else set()
dec_show = decoy_guids if "Decoys" in overlay else set()

# ---- Side-by-side renderers -------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Graph")
    clicked = interactive_agraph(
        g,
        violation_guids=vio_show,
        decoy_guids=dec_show,
        selected_guid=current,
        height=620,
        key="model_view_graph",
    )
    if clicked and clicked != current:
        set_selected_node(clicked)
        st.rerun()

with right:
    st.subheader("IFC 3D")
    if not entry["ifc_path"] or not Path(entry["ifc_path"]).exists():
        st.warning("IFC dosyası bulunamadı — sadece graph görüntülenebilir.")
    else:
        try:
            meshes = _cached_meshes(entry["ifc_path"], _mtime_safe(entry["ifc_path"]))
        except ImportError as e:
            st.error(f"ifcopenshell kullanılamıyor: {e}")
            meshes = []
        except Exception as e:
            st.error(f"IFC açılamadı: {e}")
            meshes = []
        if meshes:
            fig = build_figure(
                meshes,
                violation_guids=vio_show, decoy_guids=dec_show,
                selected_guid=current, height=620,
            )
            st.plotly_chart(fig, use_container_width=True)

# ---- Inspector --------------------------------------------------------------
if current:
    nd = g.nodes[current]
    st.divider()
    st.subheader(f"🔎 {nd.get('ifc_type', '?')} — {current}")
    info_cols = st.columns(3)
    with info_cols[0]:
        st.markdown("**Attributes**")
        st.json(nd.get("attributes") or {}, expanded=False)
    with info_cols[1]:
        st.markdown("**Psets**")
        st.json(nd.get("psets") or {}, expanded=False)
    with info_cols[2]:
        st.markdown("**Etiketler**")
        is_v = current in violation_guids
        is_d = current in decoy_guids
        st.write("• İhlal mi?", "✅ Evet" if is_v else "—")
        st.write("• Decoy mi?", "🪤 Evet" if is_d else "—")
        doc = labels_summary(entry) or {}
        match = [l for l in doc.get("labels", []) if l.get("ifc_global_id") == current]
        if match:
            st.json(match[0], expanded=False)
