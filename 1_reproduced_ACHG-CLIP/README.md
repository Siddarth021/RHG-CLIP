# ACHG-CLIP Reproduction: Final Production Codebase

**Paper Reference:** *A Few-Shot Class Incremental Learning Method Using Graph Neural Networks* (IEEE Transactions on Image Processing 2026, Ma et al.)  
**Architecture:** ViT-B/16 (frozen, 512 $\to$ 768 projection) + 4-layer GIN (16 units) + ACGA (64 units) + HGN-EC with Symplectic Euler ($dt=0.01$, $\lambda=0.04$)  
**Trainable Parameters:** 430,910  
**Optimizer:** Lion ($\text{lr}=0.000325$, $\text{weight\_decay}=10^{-3}$) with CosineAnnealingWarmupRestarts  

---

## 1. Directory Overview

This directory (`ACHG-CLIP-REPRODUCED-FINAL`) contains the clean, production-ready codebase for reproducing the paper without extraneous historical results.

- `train_achg_official.py`: Official standalone trainer for CIFAR-100, miniImageNet, and CUB-200.
- `run_ttest_suite.py`: Automated 10-seed benchmarking suite and Student's t-test hypothesis reporting pipeline.
- `models/achg_clip_official.py`: Exact official PyTorch model implementation.
- `configs/`: Benchmark configuration files.
- `docs/`: Scientific logs and blueprint documentation.

---

## 2. Multi-Seed & Student's t-Test Suite (`run_ttest_suite.py`)

To evaluate the model across 10 random seeds (`[42, 100, 2023, 2024, 777, 888, 999, 1234, 4321, 5555]`) and generate a publication-ready statistical report with Student's t-tests:

### Full Run Across All 3 Datasets (10 Seeds Each):
```bash
"/home/aidslab/Works on My Machine/S20240010072/V3/S20240010072/bin/python" run_ttest_suite.py \
  --datasets cifar100 miniimagenet cub200 \
  --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
  --base_epochs 3 \
  --incremental_epochs 5 \
  --output_dir results_ttest
```

### Run on a Single Dataset (e.g. CUB-200):
```bash
"/home/aidslab/Works on My Machine/S20240010072/V3/S20240010072/bin/python" run_ttest_suite.py \
  --datasets cub200 \
  --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
  --base_epochs 3 \
  --output_dir results_ttest
```

### Generate/Refresh Report from Completed Runs (No Re-training):
```bash
"/home/aidslab/Works on My Machine/S20240010072/V3/S20240010072/bin/python" run_ttest_suite.py \
  --report_only \
  --output_dir results_ttest
```

Outputs are automatically generated at:
- `results_ttest/statistical_ttest_report.md`
- `results_ttest/statistical_ttest_report.json`

---

## 3. Single-Seed Benchmark Execution (`train_achg_official.py`)

To execute a single run directly:

```bash
# CIFAR-100 (3 Base Epochs)
"/home/aidslab/Works on My Machine/S20240010072/V3/S20240010072/bin/python" train_achg_official.py \
  --dataset cifar100 --seed 42 --base_epochs 3 --output_dir results/cifar100_3ep

# miniImageNet (3 Base Epochs)
"/home/aidslab/Works on My Machine/S20240010072/V3/S20240010072/bin/python" train_achg_official.py \
  --dataset miniimagenet --seed 42 --base_epochs 3 --output_dir results/miniimagenet_3ep

# CUB-200 (3 Base Epochs)
"/home/aidslab/Works on My Machine/S20240010072/V3/S20240010072/bin/python" train_achg_official.py \
  --dataset cub200 --seed 42 --base_epochs 3 --output_dir results/cub200_3ep
```
