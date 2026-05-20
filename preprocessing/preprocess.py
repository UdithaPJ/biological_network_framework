"""
preprocessing/preprocess.py — GRN Dataset Preprocessing Pipeline
=================================================================
Converts a raw TSV/CSV edge-list into CSR/COO sparse graph formats
ready for algorithm benchmarking. No timing is recorded here.

OUTPUT
------
  data/preprocessed/<dataset_name>.npz   — scipy sparse CSR matrix
  data/preprocessed/<dataset_name>_nodes.json — {node_label: int_index}

USAGE (command line)
--------------------
  # Directed graph, TRRUST default columns (no header, tab-separated):
  python preprocessing/preprocess.py --dataset trrust

  # Explicit file with a header row, comma-separated, undirected:
  python preprocessing/preprocess.py \\
      --dataset trrust \\
      --file data/raw/trrust_rawdata.human.tsv \\
      --sep "\\t" \\
      --source TF \\
      --target Target \\
      --undirected

  # With an explicit weight column and no weight normalisation:
  python preprocessing/preprocess.py \\
      --dataset mynet \\
      --file data/raw/mynet.csv \\
      --sep "," \\
      --source src \\
      --target dst \\
      --weight score \\
      --no-normalize

DEPENDENCIES
------------
  numpy, scipy, pandas, networkx (validation only), json, argparse, os
"""

import argparse
import json
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RAW_DIR = os.path.join(_ROOT, "data", "raw")
_PRE_DIR = os.path.join(_ROOT, "data", "preprocessed")

# ---------------------------------------------------------------------------
# TRRUST-specific defaults
# ---------------------------------------------------------------------------

_TRRUST_DEFAULTS = {
    "sep": "\t",
    "source_col": 0,   # column index when there is no header
    "target_col": 1,
    "weight_col": None,
    "header": None,    # pandas read_csv argument
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_raw_file(dataset: str, explicit_path: str | None) -> str:
    """Return the raw file path, searching data/raw/ when not given explicitly."""
    if explicit_path:
        if not os.path.isfile(explicit_path):
            sys.exit(f"[ERROR] File not found: {explicit_path}")
        return explicit_path

    candidates = [
        f for f in os.listdir(_RAW_DIR)
        if os.path.splitext(f)[0].lower() == dataset.lower()
        or f.lower().startswith(dataset.lower())
    ]
    if not candidates:
        sys.exit(
            f"[ERROR] No raw file found for dataset '{dataset}' in {_RAW_DIR}.\n"
            f"        Pass --file <path> explicitly, or place the file in {_RAW_DIR}."
        )
    chosen = sorted(candidates)[0]
    print(f"[INFO]  Auto-detected raw file: {chosen}")
    return os.path.join(_RAW_DIR, chosen)


def _load_edges(
    filepath: str,
    sep: str,
    source_col,
    target_col,
    weight_col,
    header,
) -> pd.DataFrame:
    """
    Load edges from a flat file into a DataFrame with columns
    ['source', 'target', 'weight'].
    """
    df = pd.read_csv(filepath, sep=sep, header=header, dtype=str)

    # Accept column names or integer positions
    src = df.iloc[:, source_col] if isinstance(source_col, int) else df[source_col]
    tgt = df.iloc[:, target_col] if isinstance(target_col, int) else df[target_col]

    edges = pd.DataFrame({"source": src.str.strip(), "target": tgt.str.strip()})

    if weight_col is not None:
        w = df.iloc[:, weight_col] if isinstance(weight_col, int) else df[weight_col]
        edges["weight"] = pd.to_numeric(w, errors="coerce").fillna(1.0)
    else:
        edges["weight"] = 1.0

    return edges


def _build_node_index(sources: pd.Series, targets: pd.Series) -> dict[str, int]:
    """Map unique node labels to contiguous integer indices."""
    nodes = sorted(set(sources).union(set(targets)))
    return {node: idx for idx, node in enumerate(nodes)}


def _clean_edges(
    edges: pd.DataFrame,
    node2idx: dict[str, int],
    undirected: bool,
) -> pd.DataFrame:
    """
    1. Drop rows whose source or target is not in node2idx (shouldn't happen,
       but guards against empty strings).
    2. Remove self-loops.
    3. For undirected graphs, canonicalise (u,v) so u <= v, then deduplicate.
    4. For directed graphs, deduplicate (u,v) pairs, keeping max weight.
    """
    edges = edges[
        edges["source"].isin(node2idx) & edges["target"].isin(node2idx)
    ].copy()

    # Self-loops
    edges = edges[edges["source"] != edges["target"]]

    if undirected:
        # Canonicalise so the smaller-index node is always 'source'
        row_i = edges["source"].map(node2idx)
        row_j = edges["target"].map(node2idx)
        swap = row_i > row_j
        edges.loc[swap, ["source", "target"]] = (
            edges.loc[swap, ["target", "source"]].values
        )

    # Deduplicate: keep maximum weight among parallel edges
    edges = (
        edges.groupby(["source", "target"], sort=False)["weight"]
        .max()
        .reset_index()
    )

    return edges


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]; if all weights identical, return ones."""
    lo, hi = weights.min(), weights.max()
    if hi == lo:
        return np.ones_like(weights, dtype=np.float32)
    return ((weights - lo) / (hi - lo)).astype(np.float32)


def _build_sparse(
    edges: pd.DataFrame,
    node2idx: dict[str, int],
    n: int,
    undirected: bool,
) -> sp.csr_matrix:
    """Build a scipy CSR matrix from the cleaned edge DataFrame."""
    row = edges["source"].map(node2idx).to_numpy(dtype=np.int32)
    col = edges["target"].map(node2idx).to_numpy(dtype=np.int32)
    data = edges["weight"].to_numpy(dtype=np.float32)

    if undirected:
        # Mirror edges so the matrix is symmetric
        row = np.concatenate([row, col])
        col = np.concatenate([col, row[: len(data)]])  # original col values
        data = np.tile(data, 2)

    coo = sp.coo_matrix((data, (row, col)), shape=(n, n))
    # sum_duplicates handles any remaining parallel edges after mirroring
    csr = coo.tocsr()
    csr.sum_duplicates()
    return csr


def _print_summary(
    dataset: str,
    n: int,
    m: int,
    undirected: bool,
    csr: sp.csr_matrix,
) -> None:
    """Print a human-readable graph summary and NetworkX connectivity check."""
    max_edges = n * (n - 1) / 2 if undirected else n * (n - 1)
    density = m / max_edges if max_edges > 0 else 0.0

    print("\n" + "=" * 55)
    print(f"  Dataset      : {dataset}")
    print(f"  Mode         : {'undirected' if undirected else 'directed'}")
    print(f"  Nodes        : {n:,}")
    print(f"  Edges        : {m:,}")
    print(f"  Density      : {density:.6f}")

    # NetworkX connectivity (validation only — not used downstream)
    cx = nx.from_scipy_sparse_array(
        csr, create_using=nx.Graph() if undirected else nx.DiGraph()
    )
    if undirected:
        connected = nx.is_connected(cx)
        n_components = nx.number_connected_components(cx)
    else:
        connected = nx.is_weakly_connected(cx)
        n_components = nx.number_weakly_connected_components(cx)

    print(f"  Connected    : {connected}")
    if not connected:
        print(f"  Components   : {n_components:,}")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def preprocess(
    dataset: str,
    filepath: str | None = None,
    sep: str = "\t",
    source_col=0,
    target_col=1,
    weight_col=None,
    header=None,
    undirected: bool = False,
    normalize: bool = True,
) -> tuple[sp.csr_matrix, dict[str, int]]:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    dataset     : short name used for output file names
    filepath    : explicit path to raw file; auto-detected if None
    sep         : field separator passed to pandas read_csv
    source_col  : column name or integer index for source nodes
    target_col  : column name or integer index for target nodes
    weight_col  : column name or integer index for edge weights; None → all 1.0
    header      : pandas header argument (None = no header row, 0 = first row)
    undirected  : if True, mirror edges and symmetrize the matrix
    normalize   : if True, min-max normalize weights to [0, 1]

    Returns
    -------
    csr         : scipy.sparse.csr_matrix
    node2idx    : dict mapping node label → integer index
    """
    os.makedirs(_PRE_DIR, exist_ok=True)

    raw_path = _resolve_raw_file(dataset, filepath)
    print(f"[INFO]  Loading raw file: {raw_path}")

    edges = _load_edges(raw_path, sep, source_col, target_col, weight_col, header)
    print(f"[INFO]  Raw edges loaded: {len(edges):,}")

    node2idx = _build_node_index(edges["source"], edges["target"])
    n = len(node2idx)

    edges = _clean_edges(edges, node2idx, undirected)
    m = len(edges)
    print(f"[INFO]  Edges after cleaning (no self-loops, no duplicates): {m:,}")

    if normalize:
        edges["weight"] = _normalize_weights(edges["weight"].to_numpy())
        print("[INFO]  Edge weights normalized to [0, 1].")

    csr = _build_sparse(edges, node2idx, n, undirected)

    # ---- Save CSR matrix (.npz) ----
    npz_path = os.path.join(_PRE_DIR, f"{dataset}.npz")
    sp.save_npz(npz_path, csr)
    print(f"[INFO]  Sparse matrix saved → {npz_path}")

    # ---- Save node index (JSON) ----
    json_path = os.path.join(_PRE_DIR, f"{dataset}_nodes.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(node2idx, fh, indent=2)
    print(f"[INFO]  Node index saved  → {json_path}")

    _print_summary(dataset, n, m, undirected, csr)

    return csr, node2idx


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preprocess a raw GRN edge-list into CSR/COO sparse format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--dataset", required=True,
        help="Short name for the dataset (used in output filenames, e.g. 'trrust').",
    )
    p.add_argument(
        "--file", default=None,
        help="Path to the raw file. Auto-detected from data/raw/ if omitted.",
    )
    p.add_argument(
        "--sep", default="\t",
        help="Field separator (default: tab). Use ',' for CSV.",
    )
    p.add_argument(
        "--source", default=None,
        help="Column name for source nodes. Defaults to column index 0.",
    )
    p.add_argument(
        "--target", default=None,
        help="Column name for target nodes. Defaults to column index 1.",
    )
    p.add_argument(
        "--weight", default=None,
        help="Column name for edge weights. Omit for unweighted (all weights = 1.0).",
    )
    p.add_argument(
        "--header", action="store_true",
        help="Set if the raw file has a header row.",
    )
    p.add_argument(
        "--undirected", action="store_true",
        help="Treat the graph as undirected (mirrors all edges).",
    )
    p.add_argument(
        "--no-normalize", dest="normalize", action="store_false",
        help="Skip weight normalization.",
    )
    p.set_defaults(normalize=True)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Resolve column specifiers: prefer named columns when --header is set,
    # otherwise fall back to positional defaults (0, 1, None).
    header_arg = 0 if args.header else None
    src_col = args.source if (args.header and args.source) else 0
    tgt_col = args.target if (args.header and args.target) else 1
    wgt_col = args.weight if (args.header and args.weight) else None

    preprocess(
        dataset=args.dataset,
        filepath=args.file,
        sep=args.sep,
        source_col=src_col,
        target_col=tgt_col,
        weight_col=wgt_col,
        header=header_arg,
        undirected=args.undirected,
        normalize=args.normalize,
    )
