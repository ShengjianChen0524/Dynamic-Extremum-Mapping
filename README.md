# Unraveling Neural Networks via Dynamic Extremum Mapping

[![arXiv](https://img.shields.io/badge/arXiv-2507.03885-b31b1b.svg)](https://arxiv.org/abs/2507.03885)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](https://www.python.org)

Official numerical verification and extensible research codebase for the paper:
> **Unraveling Neural Networks via Dynamic Extremum Mapping: An Analytical Perspective on Generalization and Optimization**  
> *Shengjian Chen* (Intelligent Robotics Center, Ji Hua Laboratory)

---

## Overview

This repository implements the **Homogeneous Extremum Solver (HES)** and reproduces all numerical verification experiments from our paper. Rather than viewing neural network learning exclusively as black-box empirical risk minimization, we formalize classification as mapping training instances onto the local extrema of coupled smooth response functions ($\nabla_x h_v^{[n]}(x^{(i)}) = \mathbf{0}$):

- **Polynomial-Time Output Selection:** Reduces output-stage extremum alignment to solving homogeneous linear systems via orthogonal null-space selection and linear programming.
- **Second-Order Local Flatness:** Enforcing zero first-order spatial gradients yields $\mathcal{O}(\Vert \Delta x \Vert^2)$ perturbation stability, eliminating linear Taylor terms and creating smooth generalization plateaus around training samples.
- **Analytical Warm-Start for Backpropagation:** Initializes network weights directly on an active, non-saturated extremum manifold using minimal anchor subsets.

---

## Repository Structure

```text
Dynamic-Extremum-Mapping/
├── assets/
│   ├── paper1/                            # Paper 1 verification plots (exp1 - exp5)
│   └── paper2/                            # Paper 2 scaling law plots (upcoming)
├── src/
│   ├── __init__.py
│   ├── solver_output.py                   # Output-stage SVD null-space + HiGHS LP solver
│   └── cluster_anchors.py                 # Geometric k-means representative anchor selection
├── experiments/
│   ├── paper1_hes_foundations/            # Paper 1: Foundations & verification (5 experiments)
│   └── paper2_scaling_laws/               # Paper 2: First-principles scaling laws (upcoming)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Key Experimental Results

### 1. Exact 1D Multi-Class Extremum Alignment (`experiments/paper1_hes_foundations/exp1_1d_alignment.py`)
Achieves **100%** classification accuracy with machine-precision stationarity ($\max |\partial h_v^{[2]}/\partial x| < 10^{-15}$), while naturally forming smooth unoccupied maxima between adjacent troughs.
<p align="center">
  <img src="assets/paper1/exp1_1d_extremum_alignment.png" width="75%">
</p>

### 2. 2D Extremum Plateaus & Second-Order Robustness (`experiments/paper1_hes_foundations/exp2_2d_surface_robustness.py`)
Confirms $\mathcal{O}(\Vert \Delta x \Vert^2)$ output stability under isotropic Gaussian perturbations (empirical log-log decay slope **1.99** vs. **1.00** for standard slope-based fitting).
<p align="center">
  <img src="assets/paper1/exp2_2d_robustness.png" width="88%">
</p>

### 3. Analytical Null-Space Initialization on UCI Digits (`experiments/paper1_hes_foundations/exp3_hes_initialization_bp.py`)
Initializing with just **0.74%** randomly sampled anchor instances boosts zero-shot test accuracy from 11.38% to **33.24%** and accelerates Adam backpropagation from 71.16% to **93.24%**.
<p align="center">
  <img src="assets/paper1/exp3_hes_init_bp.png" width="88%">
</p>

### 4. Modern Smooth LLM Activations (`experiments/paper1_hes_foundations/exp4_smooth_llm_activations.py`)
Validates exact stationarity alignment (**100%** accuracy, $\max \Vert \nabla_x h \Vert \sim 10^{-14}$) and strict saddle-point exclusion across **Sigmoid**, **SiLU/Swish** (LLaMA/Qwen), and **GELU** (GPT/Transformer) on the multi-class Iris dataset.
<p align="center">
  <img src="assets/paper1/exp4_smooth_llm_activations.png" width="88%">
</p>

### 5. Surface-Neighborhood Clustering & Multi-Layer Backtracking (`experiments/paper1_hes_foundations/exp5_clustering_and_multilayer.py`)
Demonstrates that geometric $k$-means representative anchors (**0.74%** of training data) boost zero-shot accuracy to **24.71%** on modern $\mathrm{SiLU}$ networks, while multi-layer backtracking ($u=3 \to 2$) resolves bottlenecked architectures ($2 \to 64 \to 24 \to 2$) to **$1.35 \times 10^{-11}$** stationarity residual within **298.8 ms**.
<p align="center">
  <img src="assets/paper1/exp5_clustering_and_multilayer.png" width="88%">
</p>

---

## Quick Start

```bash
git clone https://github.com/ShengjianChen0524/Dynamic-Extremum-Mapping.git
cd Dynamic-Extremum-Mapping
pip install -r requirements.txt

# Run numerical verification experiments
python experiments/paper1_hes_foundations/exp1_1d_alignment.py
python experiments/paper1_hes_foundations/exp2_2d_surface_robustness.py
python experiments/paper1_hes_foundations/exp3_hes_initialization_bp.py
python experiments/paper1_hes_foundations/exp4_smooth_llm_activations.py
python experiments/paper1_hes_foundations/exp5_clustering_and_multilayer.py
```

---

## Research Roadmap & Upcoming Extensions

This repository is structured for continuous expansion. Implemented and planned modules include:
- [x] Output-stage exact null-space LP solver (`u = n`) & 1D/2D/UCI Digits verification
- [x] **Geometric Cluster-Center Anchor Selection:** Integrating $k$-means representative anchor sampling (`src/cluster_anchors.py`) to improve zero-shot initialization accuracy
- [x] **Smooth LLM Activations:** Extending HES differential verification to $\mathrm{GELU}$ and $\mathrm{SiLU}/\mathrm{Swish}$ networks
- [x] **Multi-Layer Backtracking (`u < n`):** Joint tangent-space resolution for bottlenecked deep architectures
- [ ] **First-Principles Neural Scaling Laws (`experiments/paper2_scaling_laws/`):** Deriving $\alpha_D = 2/d_{\mathrm{int}}$ and capacity phase transitions from manifold coverage and null-space bounds

---

## Citation

```bibtex
@article{chen2026extremum,
  title={Unraveling Neural Networks via Dynamic Extremum Mapping: An Analytical Perspective on Generalization and Optimization},
  author={Chen, Shengjian},
  journal={arXiv preprint arXiv:2507.03885},
  year={2026}
}
```
