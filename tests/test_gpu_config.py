"""
tests/test_gpu_config.py
========================
Pytest suite for optimizer/gpu_config.py.

Covers:
  * structure of get_gpu_config() output
  * apply_config() merge semantics (override on/off)
  * unknown algorithm tolerance
  * dynamic graph-size adjustments (chunking on large, off on small)
  * module-level cache identity
  * mocked CPU-only fallback path

The 6M-edge test does NOT allocate a real sparse matrix — a tiny
``_FakeCSR`` shim with the two attributes ``apply_config`` actually
reads (``nnz`` and ``shape``) is used instead.
"""

import os
import sys

import pytest
import scipy.sparse as sp

# Make the project root importable regardless of pytest cwd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import optimizer.gpu_config as gc   # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_cache_around_each_test():
    """Force re-detection between tests so mocks take effect cleanly."""
    gc._reset_cache()
    yield
    gc._reset_cache()


class _FakeCSR:
    """Minimal CSR-like object: only ``nnz`` and ``shape`` are read."""
    def __init__(self, nnz: int, n_nodes: int = 1000):
        self.nnz = nnz
        self.shape = (n_nodes, n_nodes)


def fake_csr(nnz: int, n_nodes: int = 1000) -> _FakeCSR:
    """Helper: build a graph-like object with given nnz without allocating memory."""
    return _FakeCSR(nnz, n_nodes)


# ---------------------------------------------------------------------------
# 1. Structure of get_gpu_config()
# ---------------------------------------------------------------------------

def test_get_gpu_config_structure():
    cfg = gc.get_gpu_config()

    # Top-level required keys
    assert "cuda_available" in cfg
    assert "recommended"    in cfg
    assert "tier"           in cfg

    # All six algorithms must be present
    for algo in ("pagerank", "louvain", "rwr", "hits", "bfs", "mcl"):
        assert algo in cfg["recommended"], f"missing recommendation for '{algo}'"
        assert "block_size" in cfg["recommended"][algo], (
            f"'{algo}' recommendation has no block_size"
        )

    if cfg["cuda_available"]:
        assert cfg["device_name"] != ""
        assert cfg["device_name"] != "none"


# ---------------------------------------------------------------------------
# 2. apply_config — no override
# ---------------------------------------------------------------------------

def test_apply_config_no_override():
    params = {"block_size": 999, "custom_param": "keep_me"}
    out = gc.apply_config("pagerank", fake_csr(nnz=500), params, override=False)

    # User-supplied values must survive
    assert out["block_size"] == 999, "user block_size was clobbered"
    assert out["custom_param"] == "keep_me", "user custom_param was dropped"

    # Recommended keys missing from user params should appear
    # (in CPU-only mode the only recommended keys are gpu_disabled / block_size / use_chunking;
    # in GPU mode pagerank adds 'precision' and 'use_shared_mem')
    cfg = gc.get_gpu_config()
    if cfg["cuda_available"]:
        assert "precision" in out
        assert "use_shared_mem" in out
    else:
        assert "gpu_disabled" in out


# ---------------------------------------------------------------------------
# 3. apply_config — override
# ---------------------------------------------------------------------------

def test_apply_config_override():
    params = {"block_size": 999}
    out = gc.apply_config("pagerank", fake_csr(nnz=500), params, override=True)

    # With override=True the recommended block_size wins.  In CPU-only mode
    # that recommendation is 0; in any GPU mode it is one of {256, 512, 1024}.
    # In every case it differs from 999.
    assert out["block_size"] != 999, (
        f"override=True did not replace block_size; got {out['block_size']}"
    )


# ---------------------------------------------------------------------------
# 4. Unknown algorithm
# ---------------------------------------------------------------------------

def test_apply_config_unknown_algorithm(capsys):
    out = gc.apply_config("nonexistent_algo", fake_csr(nnz=500), {})
    assert out == {}, "unknown algorithm should return params untouched"

    # A warning should have been printed
    captured = capsys.readouterr()
    assert "nonexistent_algo" in captured.out.lower() or \
           "warning" in captured.out.lower()


# ---------------------------------------------------------------------------
# 5. Large graph forces chunking
# ---------------------------------------------------------------------------

def test_apply_config_large_graph_forces_chunking():
    # 6,000,000 nnz — well above the 5M trigger and large enough to exceed
    # 60% of any plausible free VRAM (≈45 MB of edge data + overhead, plus
    # the recommended adjustments fire on the >5M branch).
    out = gc.apply_config(
        "pagerank",
        fake_csr(nnz=6_000_000, n_nodes=500_000),
        {"use_chunking": False},
    )
    assert out["use_chunking"] is True, (
        "6M-edge graph should have forced use_chunking=True"
    )


# ---------------------------------------------------------------------------
# 6. Small graph disables chunking
# ---------------------------------------------------------------------------

def test_apply_config_small_graph_disables_chunking():
    out = gc.apply_config("mcl", fake_csr(nnz=500), {})
    assert out["use_chunking"] is False, (
        "500-edge graph should have forced use_chunking=False"
    )


# ---------------------------------------------------------------------------
# 7. Module-level caching — same object identity
# ---------------------------------------------------------------------------

def test_caching():
    a = gc.get_gpu_config()
    b = gc.get_gpu_config()
    assert a is b, "get_gpu_config() should return the cached dict identity"


# ---------------------------------------------------------------------------
# 8. CPU-only mode (mocked)
# ---------------------------------------------------------------------------

def test_cpu_only_mode(monkeypatch, capsys):
    # Mock both detection backends as unavailable
    monkeypatch.setattr(gc, "_PYCUDA_AVAILABLE", False)
    monkeypatch.setattr(gc, "_query_pycuda",            lambda: None)
    monkeypatch.setattr(gc, "_query_nvidia_smi",        lambda: None)
    monkeypatch.setattr(gc, "_query_free_vram_nvidia_smi", lambda: None)

    # autouse fixture already reset the cache, but be explicit for clarity
    gc._reset_cache()

    cfg = gc.get_gpu_config()

    assert cfg["tier"] == "cpu_only"
    assert cfg["cuda_available"] is False
    assert cfg["device_name"] == "none"

    # Every algorithm's recommended block_size must be 0
    for algo, algo_cfg in cfg["recommended"].items():
        assert algo_cfg["block_size"] == 0, (
            f"algorithm '{algo}' should have block_size=0 in cpu_only mode"
        )
        assert algo_cfg.get("gpu_disabled") is True, (
            f"algorithm '{algo}' should have gpu_disabled=True in cpu_only mode"
        )

    # The "no CUDA device found" message should have been printed
    captured = capsys.readouterr()
    assert "no cuda device found" in captured.out.lower()


# ---------------------------------------------------------------------------
# Bonus sanity check — works with a real (tiny) scipy CSR matrix too
# ---------------------------------------------------------------------------

def test_apply_config_with_real_scipy_csr():
    A = sp.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(3, 3))
    out = gc.apply_config("hits", A, {"custom": 1})
    assert out["custom"] == 1
    assert "block_size" in out
