# ifc_graph_analysis

Graph Attention Network (GAT) baseline for **TS 9111 / TS ISO 21542
accessibility violation detection** on IFC building models.

Trained on the dataset produced by
[`doganalci/codex1`](https://github.com/doganalci/codex1): parametric
IFC baselines with injected violations and decoy (honeypot) labels.

## Task

**Node-level binary classification** — for each IFC entity (door, wall,
slab, …) predict whether it has been modified by an accessibility
violation injection.

Ground truth comes from `<violated_ifc>.labels.json`:

| label                                              | y |
|----------------------------------------------------|---|
| `status='applied' AND is_decoy=False`              | 1 |
| everything else (incl. decoys, baselines)          | 0 |

Decoy nodes carry a *fake* violation label inside the dataset but the
underlying IFC is unmodified — the model must learn to ignore them.
We track this with **`decoy_fpr`** (rate at which decoys are predicted
positive) as a first-class metric alongside precision/recall/F1.

## Layout

```
data/
  sqlite_reader.py     read-only access to codex1's violation_pool.sqlite
  graph_loader.py      graph.json + labels.json → (networkx, y, decoy_set)
  features.py          one-hot ifc_type + numeric attrs → node feature matrix
  pyg_dataset.py       torch_geometric.data.InMemoryDataset
  splits.py            train/val/test split, stratified by baseline_id
model/
  gat.py               2-layer GATv2 + sigmoid head
  hetero_gat.py        per-edge-type relational GAT (HeteroData variant)
train/
  config.py            hyperparameter dataclass
  metrics.py           P/R/F1, decoy_fpr, per-category recall
  loop.py              training/eval loop
scripts/
  train.py             python -m scripts.train --dataset-root ../codex1
  evaluate.py
  export_predictions.py  emit viewer-compatible JSON
notebooks/
  01_explore.ipynb     dataset stats
  02_baseline.ipynb    first GAT run
```

## Quick start

```bash
# 1. Get a CUDA- or CPU-matched torch first.
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Then everything else.
pip install -r requirements.txt

# 3. Point at a codex1 checkout that has violation_pool.sqlite + ifc_models/.
python -m scripts.train --dataset-root ~/Desktop/codex1 --epochs 50
```

## Data assumptions

The dataset root must look like:

```
<root>/
  violation_pool.sqlite
  ifc_models/
    baseline/<id>.graph.json
    violated/<id>.graph.json
    violated/<id>.labels.json
```

`graph.json` is `nx.node_link_data(g, edges="links")` over a
`MultiDiGraph`; node ids are IFC `GlobalId`s that line up 1:1 with
`labels.json[*].ifc_global_id`. See `codex1/violation_pool/ifc_graph.py`
for the schema and `codex1/violation_pool/ifc_inject.py` for label
generation (including decoy injection).

## Status

MVP scaffold. Currently exercises the data path end-to-end and trains a
homogeneous-graph GAT with edge-type as an integer feature. The
`HeteroGAT` variant is wired up but not yet tuned.
