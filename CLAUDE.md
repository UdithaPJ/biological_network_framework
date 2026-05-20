# CLAUDE.md — FYP: GPU-Accelerated Biological Network Framework

## Project structure
biological_network_framework/
├── data/raw/ and data/preprocessed/
├── preprocessing/preprocess.py
├── algorithms/  (mcl, pagerank, mce, rwr, bfs, hits, louvain, gnn, motif)
├── benchmark/runner.py and benchmark/results/
├── optimizer/gpu_config.py
├── analysis/dashboard.py
└── main.py

## Coding rules
- Every algorithm file must implement three functions: _cpu_single, _cpu_multi, _gpu
- Timing must use time.perf_counter() for CPU and CUDA events for GPU
- Timing covers ONLY the algorithm on a loaded dataset, never file I/O
- All results saved as CSV/JSON to benchmark/results/
- Target hardware: mid-range NVIDIA GPUs (RTX 20-series, specifically RTX 2060 with 6 GB VRAM for testing/available for testing)
- Dependencies: numpy, scipy, pandas, cupy, pycuda, matplotlib, seaborn
- Always add docstrings explaining biological use of each algorithm