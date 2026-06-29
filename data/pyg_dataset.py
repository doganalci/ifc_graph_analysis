"""`torch_geometric.data.InMemoryDataset` over a codex1 dataset root.

Each violated IFC becomes one `Data` graph:
    x          [N, FEATURE_DIM] float32
    edge_index [2, E]           long
    edge_type  [E]              long  — index into EDGE_TYPES
    y          [N]              long  — 0/1
    decoy_mask [N]              bool  — True where a decoy label was attached
    category   list[str | None] (stored as a Python list on the Data object)
    ifc_id, baseline_id        identifiers for splitting / reporting

By default baselines are not included — they contribute only negatives,
and including them dilutes the positive rate. Set
`include_baselines=True` to mix them in (e.g. for graph-level tasks).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset

from .features import FEATURE_DIM, build_node_features
from .graph_loader import EDGE_TYPES, Sample, load_sample
from .sqlite_reader import DatasetReader, iter_violated_with_paths


_EDGE_INDEX = {t: i for i, t in enumerate(EDGE_TYPES)}


def sample_to_data(sample: Sample) -> Data:
    """Lift a `Sample` into a PyG `Data` object."""
    g = sample.graph
    X, node_ids = build_node_features(g)
    idx_of = {nid: i for i, nid in enumerate(node_ids)}

    src: list[int] = []
    dst: list[int] = []
    et: list[int] = []
    for u, v, ed in g.edges(data=True):
        if u not in idx_of or v not in idx_of:
            continue
        src.append(idx_of[u])
        dst.append(idx_of[v])
        et.append(_EDGE_INDEX.get(ed.get("rel", ""), 0))

    edge_index = (
        torch.tensor([src, dst], dtype=torch.long)
        if src
        else torch.empty((2, 0), dtype=torch.long)
    )
    edge_type = torch.tensor(et, dtype=torch.long) if et else torch.empty((0,), dtype=torch.long)

    y_vec = np.array([sample.y[nid] for nid in node_ids], dtype=np.int64)
    decoy_mask = np.array([nid in sample.decoy_guids for nid in node_ids], dtype=bool)
    categories = [sample.category_per_pos.get(nid) for nid in node_ids]

    data = Data(
        x=torch.from_numpy(X),
        edge_index=edge_index,
        edge_type=edge_type,
        y=torch.from_numpy(y_vec),
        decoy_mask=torch.from_numpy(decoy_mask),
    )
    # Non-tensor metadata; PyG stores arbitrary attrs on the Data object.
    data.node_ids = node_ids
    data.categories = categories
    data.ifc_id = sample.ifc_id
    data.baseline_id = sample.baseline_id
    data.kind = sample.kind
    return data


class IFCViolationDataset(InMemoryDataset):
    """In-memory PyG dataset built from a codex1 dataset root.

    Args:
        root: directory under which we keep a `cache/` subdir for the
            processed tensor file. Pass any writable path.
        dataset_root: path to the codex1 checkout (the one that owns
            `violation_pool.sqlite` + `ifc_models/`).
    """

    def __init__(
        self,
        root: str | Path,
        dataset_root: str | Path,
        include_baselines: bool = False,
        transform: Callable | None = None,
    ):
        self._dataset_root = Path(dataset_root).expanduser().resolve()
        self._include_baselines = include_baselines
        super().__init__(str(Path(root)), transform=transform)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return []

    @property
    def processed_file_names(self) -> list[str]:
        suffix = "_with_base" if self._include_baselines else ""
        return [f"ifc_violation{suffix}.pt"]

    def download(self) -> None:  # noqa: D401
        return None

    def process(self) -> None:
        data_list: list[Data] = []
        with DatasetReader(self._dataset_root) as reader:
            for entry in iter_violated_with_paths(reader):
                sample = load_sample(
                    entry.graph_path, entry.labels_path, ifc_id=entry.id
                )
                data_list.append(sample_to_data(sample))
            if self._include_baselines:
                for entry in reader.list_baselines():
                    if not (entry.graph_path and entry.graph_path.exists()):
                        continue
                    sample = load_sample(entry.graph_path, None, ifc_id=entry.id)
                    data_list.append(sample_to_data(sample))
        if not data_list:
            raise RuntimeError(
                f"No violated IFCs with graph+labels found under {self._dataset_root}"
            )
        self.save(data_list, self.processed_paths[0])

    @property
    def feature_dim(self) -> int:
        return FEATURE_DIM

    @property
    def num_edge_types(self) -> int:
        return len(EDGE_TYPES)


# ---------------------------------------------------------------------------
# Cache-bypass builder.
#
# The UI sends per-pool / per-IFC filters that change every session, so
# caching to disk per filter combo would waste space and confuse users
# who watch dataset sizes change. This builder loads everything into a
# plain list of Data objects, no on-disk cache. It also has a more
# permissive filter than the upstream `IFCViolationDataset` (accepts
# status='partial', skips violated without labels with a clear log).

def build_data_list(
    dataset_root: str | Path,
    *,
    ifc_ids: list[str] | set[str] | None = None,
    include_baselines: bool = False,
    on_skip: "Callable[[str, str], None] | None" = None,
) -> list[Data]:
    """Return PyG `Data` objects for the requested IFC ids.

    Args:
        dataset_root: codex1 root directory.
        ifc_ids: if given, restrict to these ids. None = take all.
        include_baselines: also include baseline IFCs as all-negative
            examples.
        on_skip: optional callback `(ifc_id, reason)` for each entry
            that was excluded, so the UI can surface why the dataset
            shrank ('no graph', 'no labels').
    """
    keep: set[str] | None = set(ifc_ids) if ifc_ids is not None else None
    data_list: list[Data] = []

    with DatasetReader(dataset_root) as reader:
        candidates: list = []
        for status in ("ok", "partial"):
            candidates.extend(reader.list_models(kind="violated", status=status))
            if include_baselines:
                candidates.extend(reader.list_models(kind="baseline", status=status))

        seen: set[str] = set()
        for e in candidates:
            if e.id in seen:
                continue
            seen.add(e.id)
            if keep is not None and e.id not in keep:
                continue
            if not (e.graph_path and e.graph_path.exists()):
                if on_skip:
                    on_skip(e.id, "graph yok")
                continue
            labels_path = (
                str(e.labels_path)
                if (e.labels_path and e.labels_path.exists())
                else None
            )
            if e.kind == "violated" and labels_path is None:
                if on_skip:
                    on_skip(e.id, "labels yok")
                continue
            sample = load_sample(str(e.graph_path), labels_path, ifc_id=e.id)
            data_list.append(sample_to_data(sample))

    return data_list
