_Contact via GitHub or email if you want to see the codes._

# Learning HNSW Graph Construction via Query Supervision

## What This Project Does

HNSW (Hierarchical Navigable Small World) is the most widely deployed approximate
nearest neighbor algorithm in production, used by Spotify, Google, Pinecone,
Weaviate, and most modern vector databases. Its construction is governed by fixed
heuristics and manually chosen parameters with no reference to actual query
workloads.

This project asks: **can we replace those fixed decisions with learned ones?**

I targeted three levels of HNSW construction:

| Level | What We Learn | Method |
|---|---|---|
| Global parameters | Best M and ef_construction for a given dataset | Bayesian optimization (Optuna TPE) |
| Layer assignment | Which layer each node should occupy | XGBoost regressor trained on node centrality |
| Neighbor selection | Which nodes each node should connect to | XGBoost classifier trained on edge features from query traces |

---

## Key Results

Evaluated on Fashion-MNIST (60,000 × 784 vectors, ann-benchmarks suite).
Metric: Recall@10 vs QPS frontier (AUC under log-QPS curve).

| Method | M | ef_con | AUC | Notes |
|---|---|---|---|---|
| Vanilla HNSW | 16 | 200 | 0.9850 | Baseline |
| Bayesian Opt | 48 | 400 | 0.9908 | Phase 2 |
| Grid Search | 48 | 400 | 0.9939 | Phase 2 |
| Random Search | 48 | 400 | 0.9947 | Phase 2 |
| Learned Layer Assignment | 48 | 400 | 0.9958 | Phase 3, N=60K |

All Phase 2 methods converged on M=48, ef_con=400. The Bayesian optimizer
found this automatically in 50 trials.

The learned layer assignment model achieved Pearson r = 0.9215 on validation
and produced a layer distribution matching theoretical expectation exactly
(Layer 1: 1,224 nodes, expected 1,250).

The learned neighbor selection model achieved 89.3% validation accuracy.
Most important feature: directional diversity (importance 0.596) — independently
confirming the original HNSW paper's diversity heuristic.

---

## Technical Contributions

**1. CustomHNSW — pure Python HNSW implementation**  
hnswlib is a compiled C++ library with no API hooks for layer assignment or
neighbor selection. I built a complete Python reimplementation of Malkov &
Yashunin (2018) with two optional learned components:
- `routing_scores` — replaces the random exponential draw in layer assignment
- `neighbor_scorer` — replaces the geometric heuristic in neighbor selection

Setting either to `None` gives standard HNSW behavior enabling clean ablation.
Interface matches hnswlib exactly (`set_ef()`, `knn_query()`).

**2. Rank-normalized centrality-based layer assignment**  
Routing scores are rank-normalized to Uniform(0,1], then inverted:
`draw = 1 − routing_score`. This preserves the layer distribution shape exactly
while making assignment data-driven rather than random.

**3. Query trace supervision**  
8,000 training queries run through a preliminary hnswlib index with ef_search=100.
Visit counts across all queries give per-node traversal frequency in 1.5 seconds.
Used as input features, not training target (avoids circular reasoning).

**4. Phase 4 fair ablation**  
All variants compared at identical N=5,000 using CustomHNSW — isolating algorithm
differences from implementation language differences.

---

## Honest Limitations

- **Python vs C++ gap:** CustomHNSW builds 60,000 vectors in ~40 minutes.
  hnswlib does it in 5 seconds. Same algorithm but 50-100x slower due to Python
  'for' loops with no SIMD vectorization. A C++ or Cython port is the immediate
  next step.
- **Learned neighbor selection** was evaluated on N=2,000 only. Full N=60,000
  would require ~14 hours in Python.
- **Single dataset:** Only Fashion-MNIST was evaluated. SIFT1M and GloVe-100
  remain future work.
- **Traversal approximation:** hnswlib does not expose exact beam search paths.
  Top-ef_search returned candidates are used as a proxy.

---

## Stack

Python 3.12 · hnswlib · XGBoost · Optuna · NumPy · scikit-learn · h5py · Kaggle Notebooks
Dataset: [ann-benchmarks Fashion-MNIST](http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5)
