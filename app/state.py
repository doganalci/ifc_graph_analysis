"""Shared session state + cached dataset accessors for the Streamlit app.

All pages call into these helpers so the dataset root and currently
selected model are consistent across tabs, and heavy operations
(opening the sqlite, tessellating IFC geometry, loading large graphs)
happen once per resource.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

import sys

# Allow `from data import ...` when running `streamlit run app.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.graph_loader import load_sample
from data.sqlite_reader import DatasetReader, IFCEntry, iter_violated_with_paths


_DATASET_ROOT_KEY = "ifc_ga.dataset_root"
_MODEL_ID_KEY = "ifc_ga.model_id"
_SELECTED_NODE_KEY = "ifc_ga.selected_node"


def default_dataset_root() -> str:
    return (
        os.environ.get("IFC_DATASET_ROOT")
        or str(Path.home() / "Desktop" / "codex1")
    )


def get_dataset_root() -> str:
    return st.session_state.get(_DATASET_ROOT_KEY, default_dataset_root())


def set_dataset_root(p: str) -> None:
    st.session_state[_DATASET_ROOT_KEY] = p


def get_selected_model_id() -> str | None:
    return st.session_state.get(_MODEL_ID_KEY)


def set_selected_model_id(mid: str | None) -> None:
    st.session_state[_MODEL_ID_KEY] = mid


def get_selected_node() -> str | None:
    return st.session_state.get(_SELECTED_NODE_KEY)


def set_selected_node(guid: str | None) -> None:
    st.session_state[_SELECTED_NODE_KEY] = guid


# ----- Cached dataset readers ------------------------------------------------
#
# Streamlit caches keyed on the dataset root + each file's mtime so the
# cache invalidates if codex1 regenerates the IFC models.

def _mtime(p: str | os.PathLike | None) -> float:
    if not p:
        return 0.0
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0.0


@st.cache_resource(show_spinner=False)
def _open_reader(root: str) -> DatasetReader:
    return DatasetReader(root)


def reader_for(root: str | None = None) -> DatasetReader:
    return _open_reader(root or get_dataset_root())


@st.cache_data(show_spinner=False)
def list_entries(root: str, kind: str | None = "violated") -> list[dict]:
    """Return IFC entries as plain dicts (cacheable).

    `kind=None` lists all; otherwise filters by 'baseline' | 'violated'.
    """
    rd = _open_reader(root)
    entries = rd.list_models(kind=kind) if kind else rd.list_models()
    out: list[dict] = []
    for e in entries:
        # Skip entries whose on-disk artefacts are missing.
        if not e.graph_path or not e.graph_path.exists():
            continue
        out.append({
            "id": e.id,
            "kind": e.kind,
            "name": e.name,
            "parent_id": e.parent_id,
            "ifc_path": str(e.ifc_path) if e.ifc_path else None,
            "graph_path": str(e.graph_path),
            "labels_path": str(e.labels_path) if e.labels_path else None,
            "meta_path": str(e.meta_path) if e.meta_path else None,
            "status": e.status,
        })
    return out


def entry_by_id(root: str, model_id: str) -> dict | None:
    for e in list_entries(root, kind=None):
        if e["id"] == model_id:
            return e
    return None


@st.cache_data(show_spinner=False)
def load_sample_cached(graph_path: str, labels_path: str | None,
                       graph_mtime: float, labels_mtime: float,
                       ifc_id: str) -> Any:
    """Load and cache a (graph, labels) pair.

    `graph_mtime` / `labels_mtime` are part of the cache key so that
    regenerating the dataset in codex1 invalidates this entry.
    """
    return load_sample(graph_path, labels_path, ifc_id=ifc_id)


def load_sample_for(entry: dict):
    return load_sample_cached(
        entry["graph_path"], entry.get("labels_path"),
        _mtime(entry["graph_path"]), _mtime(entry.get("labels_path")),
        entry["id"],
    )


# ----- Sidebar UI ------------------------------------------------------------

def sidebar_config() -> dict | None:
    """Standard sidebar shown on every page.

    Lets the user pick the codex1 dataset root and the IFC model under
    inspection. Returns the entry dict for the chosen model, or None
    if no valid choice yet.
    """
    st.sidebar.title("IFC Graph Analysis")
    st.sidebar.caption("codex1 dataset üzerinde GAT + analiz aracı")

    current = get_dataset_root()
    root = st.sidebar.text_input(
        "codex1 dataset root",
        value=current,
        help="`violation_pool.sqlite` ve `ifc_models/` içeren klasör.",
    )
    if root != current:
        set_dataset_root(root)
        list_entries.clear()  # type: ignore[attr-defined]

    if not Path(root).expanduser().exists():
        st.sidebar.error(f"Klasör bulunamadı: {root}")
        return None
    if not (Path(root).expanduser() / "violation_pool.sqlite").exists():
        st.sidebar.error("violation_pool.sqlite bulunamadı.")
        return None

    try:
        entries = list_entries(root, kind=None)
    except Exception as e:
        st.sidebar.error(f"DB okunamadı: {e}")
        return None
    if not entries:
        st.sidebar.warning("Henüz yüklü IFC modeli yok.")
        return None

    kinds = sorted({e["kind"] for e in entries})
    kind = st.sidebar.selectbox("Tür", options=kinds,
                                index=kinds.index("violated") if "violated" in kinds else 0)
    filtered = [e for e in entries if e["kind"] == kind]

    labels = [f"{e['name']}  ·  {e['id'][:8]}" for e in filtered]
    current_id = get_selected_model_id()
    idx = next((i for i, e in enumerate(filtered) if e["id"] == current_id), 0)
    sel = st.sidebar.selectbox("IFC modeli", options=list(range(len(filtered))),
                               index=min(idx, len(filtered) - 1),
                               format_func=lambda i: labels[i])
    entry = filtered[sel]
    set_selected_model_id(entry["id"])

    st.sidebar.divider()
    st.sidebar.caption(f"📄 {Path(entry['ifc_path']).name if entry['ifc_path'] else '—'}")
    if entry["parent_id"]:
        st.sidebar.caption(f"baseline → `{entry['parent_id'][:8]}`")
    return entry


def labels_summary(entry: dict) -> dict | None:
    """Return the labels.json doc for a violated IFC, or None."""
    lp = entry.get("labels_path")
    if not lp or not Path(lp).exists():
        return None
    try:
        return json.loads(Path(lp).read_text(encoding="utf-8"))
    except Exception:
        return None
