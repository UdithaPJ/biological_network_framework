"""
tests/integration_test.py
=========================
Integration tests for the refactored MCL and PageRank algorithm modules.

Tests confirm:
  - MCL returns the required 'note' field and uses explicit symmetrization.
  - PageRank returns 'top_regulators' / 'top_targets' (not the old 'top_nodes').
  - PageRank dangling mass flows ONLY to active (out-degree > 0) nodes.
  - All cluster / score arrays have correct length and valid values.

Run from the project root:
    python tests/integration_test.py
"""

import os
import sys
import warnings

import numpy as np
import scipy.sparse as sp

# Make the project root importable regardless of invocation directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.mcl import mcl_cpu_single
from algorithms.pagerank import pagerank_cpu_single


# ---------------------------------------------------------------------------
# Shared fixture: tiny directed GRN
# ---------------------------------------------------------------------------

def make_small_grn() -> sp.csr_matrix:
    """
    Build a minimal directed GRN for deterministic testing.

    Topology (6 nodes):
        TFs (out-degree > 0):  nodes 0, 1, 2
        Targets (out-degree 0): nodes 3, 4, 5

    Edges:
        0 → 1             (TF cascade: TF 0 regulates TF 1 — auto-regulatory)
        0 → 3,  0 → 4
        1 → 3,  1 → 5
        2 → 4,  2 → 5

    The TF→TF edge (0→1) breaks the otherwise perfect symmetry of the graph.
    Without it, every node would converge to score 1/6 regardless of the
    dangling redistribution strategy (a mathematical artefact of the symmetric
    topology, not a bug in the code).  With the extra edge, TF 1 accumulates
    mass both from dangling redistribution AND from TF 0's directed edge,
    causing the TF mean to exceed the target mean in steady state.

    Expected properties after PageRank with TF-only dangling redistribution:
        - TFs should have higher mean score than targets because dangling mass
          (from nodes 3, 4, 5) is sent back only to TFs 0, 1, 2, and TF 1
          additionally receives direct edge mass from TF 0.
        - Scores must sum to approximately 1.0.
    """
    N    = 6
    rows = [0, 0, 0, 1, 1, 2, 2]
    cols = [1, 3, 4, 3, 5, 4, 5]
    data = [1.0] * 7
    return sp.csr_matrix((data, (rows, cols)), shape=(N, N))


# ---------------------------------------------------------------------------
# MCL tests
# ---------------------------------------------------------------------------

def test_mcl_note_field() -> None:
    """MCL output must contain a 'note' field that mentions symmetrization."""
    result = mcl_cpu_single(make_small_grn(), {})
    assert "note" in result, (
        "MCL result dict is missing the required 'note' field.\n"
        f"Keys present: {list(result.keys())}"
    )
    assert "symmetrized" in result["note"].lower(), (
        f"MCL 'note' does not mention symmetrization: '{result['note']}'"
    )
    print("PASS  test_mcl_note_field")


def test_mcl_cluster_assignments_length() -> None:
    """cluster_assignments must cover every node exactly once."""
    A = make_small_grn()
    result = mcl_cpu_single(A, {})
    labels = result["cluster_assignments"]
    assert len(labels) == A.shape[0], (
        f"Expected {A.shape[0]} labels, got {len(labels)}"
    )
    print("PASS  test_mcl_cluster_assignments_length")


def test_mcl_cluster_ids_valid() -> None:
    """All cluster IDs must be in range [0, num_clusters)."""
    result = mcl_cpu_single(make_small_grn(), {"max_iter": 50})
    labels       = result["cluster_assignments"]
    num_clusters = result["num_clusters"]
    bad = [l for l in labels if not (0 <= l < num_clusters)]
    assert not bad, (
        f"Invalid cluster label(s) found: {bad}  (num_clusters={num_clusters})"
    )
    print("PASS  test_mcl_cluster_ids_valid")


def test_mcl_required_keys() -> None:
    """MCL result must contain all required keys."""
    required = {"cluster_assignments", "num_clusters", "iterations",
                "converged", "note"}
    result = mcl_cpu_single(make_small_grn(), {})
    missing = required - result.keys()
    assert not missing, f"MCL result missing keys: {missing}"
    print("PASS  test_mcl_required_keys")


# ---------------------------------------------------------------------------
# PageRank tests
# ---------------------------------------------------------------------------

def test_pagerank_no_top_nodes_field() -> None:
    """The deprecated 'top_nodes' key must NOT appear in PageRank output."""
    result = pagerank_cpu_single(make_small_grn(), {})
    assert "top_nodes" not in result, (
        "PageRank result still contains deprecated 'top_nodes' key"
    )
    print("PASS  test_pagerank_no_top_nodes_field")


def test_pagerank_required_fields() -> None:
    """PageRank must return exactly the new required fields."""
    required = {"scores", "iterations", "converged",
                "top_regulators", "top_targets"}
    result = pagerank_cpu_single(make_small_grn(), {})
    missing = required - result.keys()
    assert not missing, f"PageRank result missing keys: {missing}"
    print("PASS  test_pagerank_required_fields")


def test_pagerank_top_regulators_are_tfs() -> None:
    """top_regulators must only contain nodes with out_degree > 0."""
    A = make_small_grn()
    out_degrees = np.asarray(A.sum(axis=1)).flatten()
    tf_nodes    = set(int(i) for i in np.where(out_degrees > 0)[0])

    result = pagerank_cpu_single(A, {})
    for idx in result["top_regulators"]:
        assert idx in tf_nodes, (
            f"top_regulators contains non-TF node {idx} "
            f"(all TF nodes: {sorted(tf_nodes)})"
        )
    print("PASS  test_pagerank_top_regulators_are_tfs")


def test_pagerank_top_targets_are_pure_targets() -> None:
    """top_targets must only contain nodes with out_degree == 0."""
    A = make_small_grn()
    out_degrees  = np.asarray(A.sum(axis=1)).flatten()
    target_nodes = set(int(i) for i in np.where(out_degrees == 0)[0])

    result = pagerank_cpu_single(A, {})
    for idx in result["top_targets"]:
        assert idx in target_nodes, (
            f"top_targets contains non-target node {idx} "
            f"(all target nodes: {sorted(target_nodes)})"
        )
    print("PASS  test_pagerank_top_targets_are_pure_targets")


def test_pagerank_dangling_mass_to_tfs_only() -> None:
    """
    With TF-only dangling redistribution, TFs should have a higher mean
    PageRank score than pure target genes.

    In our fixture, nodes 3/4/5 are pure targets (dangling). Their mass is
    recycled exclusively to TFs 0/1/2.  Therefore TFs accumulate more score
    on average than targets.
    """
    A = make_small_grn()
    out_degrees = np.asarray(A.sum(axis=1)).flatten()

    result      = pagerank_cpu_single(A, {})
    scores      = np.array(result["scores"])
    tf_scores   = scores[out_degrees > 0]
    tgt_scores  = scores[out_degrees == 0]

    assert tf_scores.mean() > tgt_scores.mean(), (
        f"TF mean score {tf_scores.mean():.6f} should be greater than "
        f"target mean score {tgt_scores.mean():.6f} when dangling mass "
        f"is redirected only to TFs."
    )
    print("PASS  test_pagerank_dangling_mass_to_tfs_only")


def test_pagerank_scores_sum_to_one() -> None:
    """PageRank score vector must sum to approximately 1.0."""
    result = pagerank_cpu_single(make_small_grn(), {})
    total  = sum(result["scores"])
    assert abs(total - 1.0) < 1e-4, (
        f"PageRank scores sum to {total:.8f}, expected ~1.0"
    )
    print("PASS  test_pagerank_scores_sum_to_one")


def test_pagerank_scores_length() -> None:
    """scores array must have one entry per node."""
    A      = make_small_grn()
    result = pagerank_cpu_single(A, {})
    assert len(result["scores"]) == A.shape[0], (
        f"Expected {A.shape[0]} scores, got {len(result['scores'])}"
    )
    print("PASS  test_pagerank_scores_length")


def test_pagerank_uniform_fallback_warning() -> None:
    """
    When all nodes are dangling (fully disconnected graph), PageRank must
    emit a UserWarning about uniform fallback — not silently misbehave.
    """
    # Zero-edge graph: every node is dangling
    A = sp.csr_matrix((4, 4), dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = pagerank_cpu_single(A, {})

    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert any("uniform" in m.lower() for m in messages), (
        "Expected a UserWarning about uniform fallback for all-dangling graph.\n"
        f"Warnings seen: {messages}"
    )
    # Scores should still be valid (sum ≈ 1, length = 4)
    assert abs(sum(result["scores"]) - 1.0) < 1e-4
    print("PASS  test_pagerank_uniform_fallback_warning")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    tests = [
        # MCL
        test_mcl_note_field,
        test_mcl_cluster_assignments_length,
        test_mcl_cluster_ids_valid,
        test_mcl_required_keys,
        # PageRank
        test_pagerank_no_top_nodes_field,
        test_pagerank_required_fields,
        test_pagerank_top_regulators_are_tfs,
        test_pagerank_top_targets_are_pure_targets,
        test_pagerank_dangling_mass_to_tfs_only,
        test_pagerank_scores_sum_to_one,
        test_pagerank_scores_length,
        test_pagerank_uniform_fallback_warning,
    ]

    passed = failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as exc:
            print(f"FAIL  {test.__name__}: {exc}")
            failed += 1
        except Exception as exc:
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}")
            failed += 1

    print(f"\n{'=' * 55}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests.")
    if failed:
        sys.exit(1)
    print("All tests passed.")


if __name__ == "__main__":
    main()
