# BTP Final Project Submission: RHG-CLIP

**Project Title:** A Few-Shot Class Incremental Learning Method Using Graph Neural Networks  
*(Reproduction of ACHG-CLIP and Proposed RHG-CLIP Architecture)*

- **Student Name:** G Siddarth
- **Roll Number:** S20240010080
- **Batch:** BRP06
- **Institute:** Indian Institute of Information Technology, Sri City (IIIT Sri City)
- **Guided by:** Dr. Rajendra Prasath (Associate Professor, IIIT Sri City)

---

## 1. Overleaf Project Links (Sharing Enabled)

1. **Presentation Deck (13 Slides, LaTeX + PDF):**  
   [https://www.overleaf.com/project/6b098cd0372c6a1bac739982/share#5bb1983cff9b4b093015412dc52f04bd6ca4f00614510421](https://www.overleaf.com/project/6b098cd0372c6a1bac739982/share#5bb1983cff9b4b093015412dc52f04bd6ca4f00614510421)

2. **Research Paper (10 Pages, IEEE Format):**  
   [https://www.overleaf.com/project/6b098b77ae127b34362ffb21/share#0881e1e9fa73da43e59281fecbbd93d9e962f0c55363634c](https://www.overleaf.com/project/6b098b77ae127b34362ffb21/share#0881e1e9fa73da43e59281fecbbd93d9e962f0c55363634c)

Both links are verified active with public read/write link sharing enabled.

---

## 2. Project Materials & Documents

- **Presentation Slides:**
  - LaTeX Source: `4_presentation/main.tex`
  - Compiled PDF: `4_presentation/main.pdf` (13 condensed slides)
- **Research Paper:**
  - LaTeX Source: `3_paper/conference_101719.tex`
  - Compiled PDF: `3_paper/conference_101719.pdf` (10 pages)
- **Verified Experimental Evidence:**
  - Formatted text results: `5_results_and_evidence/VERIFIED_METRICS.txt`
  - Machine-readable raw metrics: `5_results_and_evidence/VERIFIED_METRICS.json`
  - Verification & audit script: `5_results_and_evidence/verify_metrics.py`

---

## 3. Executive Summary & Contributions

Few-Shot Class-Incremental Learning (FSCIL) requires continual adaptation to new visual classes from scarce examples (N-way 5-shot) while preserving previously acquired knowledge without storing raw past exemplars.

### Key Contributions
1. **Faithful 10-Seed Reproduction:** Re-implemented and thoroughly evaluated ACHG-CLIP (Ma et al., IEEE TIP 2026) across 10 matched seeds on CIFAR-100, miniImageNet, and CUB-200-2011.
2. **Identification of Geometric Flaws:**
   - *Euclidean Integration Mismatch:* Flat Euler steps in HGN-EC cause state norm inflation (+51.4% over 200 steps), destroying spherical CLIP geometry.
   - *Zero Angular Margin:* Unconstrained cosine softmax leaves no angular room for novel few-shot classes, inducing severe feature collisions.
3. **Proposed RHG-CLIP Architecture:**
   - **R-HGN-EC:** Riemannian Symplectic Integrator on the unit hypersphere $\mathbb{S}^{d-1}$ preserving exact norm dynamics (drift $< 10^{-6}$).
   - **HAM-CR:** Hyperspherical Angular-Margin Regularization compressing intra-class variance and reserving geometric room for novel classes.
   - **Ref-KD:** Reference-Anchored Distillation maintaining base prompt coordinates with zero raw exemplar memory.

### Headline Benchmark Results (10 Matched Seeds)

| Dataset | Metric | ACHG-CLIP (Reprod.) | **RHG-CLIP (Ours)** | Improvement | p-value |
|---|---|:---:|:---:|:---:|:---:|
| **CIFAR-100** | Mean Acc ($\bar{A}$) | $81.80 \pm 0.24\%$ | **$87.55 \pm 0.42\%$** | **+5.75%** | $p = 1.15 \times 10^{-13}$ |
| | Forgetting ($\Delta\text{PD}$) | $8.71 \pm 0.65\%$ | **$4.63 \pm 0.95\%$** | **-4.08%** | $p = 7.74 \times 10^{-8}$ |
| **miniImageNet** | Mean Acc ($\bar{A}$) | $84.08 \pm 0.29\%$ | **$91.42 \pm 0.44\%$** | **+7.34%** | $p = 5.61 \times 10^{-14}$ |
| | Forgetting ($\Delta\text{PD}$) | $9.11 \pm 0.61\%$ | **$4.76 \pm 0.90\%$** | **-4.35%** | $p = 1.10 \times 10^{-7}$ |
| **CUB-200-2011** | Mean Acc ($\bar{A}$) | $66.93 \pm 0.46\%$ | **$71.56 \pm 1.11\%$** | **+4.63%** | $p = 4.31 \times 10^{-8}$ |
| | Forgetting ($\Delta\text{PD}$) | $16.09 \pm 1.24\%$ | **$14.27 \pm 1.73\%$** | **-1.82%** | $p = 6.42 \times 10^{-3}$ |

---

## 4. Dataset Links

| Dataset | Classes (Base / Inc) | Official Link / Archive |
|---|---|---|
| **CIFAR-100** | 60 base / 8 sess $\times$ 5 classes | [Toronto CIFAR-100 Archive](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) |
| **miniImageNet** | 60 base / 8 sess $\times$ 5 classes | [Kaggle Dataset](https://www.kaggle.com/datasets/arjunashok33/miniimagenet) \| [CEC Google Drive](https://drive.google.com/drive/folders/11LxZCQj2FRCs0JTsf_dafvTHqFn2yGSN) |
| **CUB-200-2011** | 100 base / 10 sess $\times$ 10 classes | [Caltech CUB-200-2011 TGZ](https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz) |

---

## 5. Dataset Extraction, Preprocessing & Preparation Guide

All scripts default to reading from `./datasets/` (customizable via `--data_root <path>`).

### A. CIFAR-100
- **Automated setup:** No action needed. The training script will auto-download via torchvision into `./datasets/cifar-100-python/`.
- **Manual setup:**
  ```bash
  mkdir -p datasets
  wget https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -P datasets/
  tar -xzf datasets/cifar-100-python.tar.gz -C datasets/
  ```

### B. miniImageNet (100 classes, 60,000 images)
1. Download `miniimagenet.zip`.
2. Extract into `datasets/miniimagenet/images`:
   ```bash
   mkdir -p datasets/miniimagenet
   unzip -q miniimagenet.zip -d datasets/miniimagenet/
   ```
3. **Partitioning:** Handled automatically in `data/datasets.py` (`MiniImageNetDataset`). It alphabetically sorts class folders and samples, selecting the first 500 images per class for training and the remaining 100 images per class for testing.

### C. CUB-200-2011 (200 bird species, 11,788 images)
1. Download `CUB_200_2011.tgz`.
2. Extract into `datasets/`:
   ```bash
   mkdir -p datasets
   tar -xzf CUB_200_2011.tgz -C datasets/
   ```
3. **Partitioning:** Handled automatically by parsing `CUB_200_2011/train_test_split.txt` and `CUB_200_2011/images.txt`.

### Expected Directory Layout
```text
datasets/
├── cifar-100-python/
│   ├── meta
│   ├── train
│   └── test
├── miniimagenet/
│   └── images/
│       ├── n01440764/ (600 images)
│       └── ... (100 class folders)
└── CUB_200_2011/
    ├── images/
    │   ├── 001.Black_footed_Albatross/
    │   └── ... (200 bird species)
    ├── images.txt
    ├── train_test_split.txt
    └── classes.txt
```

### 5-Second Sanity Check
```bash
python -c "
import os
for name, p in [('CIFAR-100', 'datasets/cifar-100-python'),
                ('miniImageNet', 'datasets/miniimagenet/images'),
                ('CUB-200-2011', 'datasets/CUB_200_2011/images')]:
    print(f'[{os.path.exists(p)}] {name}: {p}')
"
```

---

## 6. Baseline Benchmark Reproductions (Comp-FSCIL & CPE-CLIP)

- **Comp-FSCIL (ICML 2024):**
  - Paper Tables I & II report the official published benchmark values from Ma et al. (IEEE TIP 2026, Tables I & II) / Zou et al. (ICML 2024):
    - CIFAR-100: Base 82.30%, Session 8 59.05%, Mean 68.96%, $\Delta$PD 23.25%
    - miniImageNet: Base 84.00%, Session 8 60.61%, Mean 70.03%, $\Delta$PD 23.39%
    - CUB-200-2011: Not included in Ma et al. (2026) Table III (archived standalone Kaggle runs are kept under `Comp_FSCIL/results/`).
  - Machine-readable logs: `Comp_FSCIL/results/all_metrics_summary.json`

- **CPE-CLIP (IEEE TIP / arXiv:2303.04277):**
  - Fully reproduced on Kaggle GPUs across all 3 datasets:
    - CIFAR-100: Base 87.70%, Session 8 80.32%, Mean 83.53%, $\Delta$PD 7.38%
    - miniImageNet: Base 89.97%, Session 8 81.70%, Mean 85.60%, $\Delta$PD 8.27%
    - CUB-200-2011: Base 80.97%, Session 10 64.36%, Mean 70.52%, $\Delta$PD 16.61%
  - Machine-readable logs: `CPE_CLIP/kaggle_results/all_metrics_summary.json`

---

## 7. Execution Commands

### 1. Run 10-Seed Suite for RHG-CLIP (Ours)
```bash
cd 2_improved_RHG-CLIP
python run_ttest_suite.py \
    --datasets cifar100 miniimagenet cub200 \
    --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
    --base_epochs 3 --incremental_epochs 5
```

### 2. Run 10-Seed Suite for Reproduced ACHG-CLIP
```bash
cd 1_reproduced_ACHG-CLIP
python run_ttest_suite.py \
    --datasets cifar100 miniimagenet cub200 \
    --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
    --base_epochs 3 --incremental_epochs 5
```

### 3. Audit & Verify All Numbers
```bash
cd 5_results_and_evidence
python verify_metrics.py
```

### 4. Run 24-Cell Component Ablation Study
```bash
cd 5_results_and_evidence
python run_ablation_all_datasets.py
```

### 5. Compile LaTeX Presentation Slides
```bash
cd 4_presentation
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### 6. Compile LaTeX Research Paper
```bash
cd 3_paper
pdflatex -interaction=nonstopmode conference_101719.tex
pdflatex -interaction=nonstopmode conference_101719.tex
```
