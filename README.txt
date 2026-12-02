================================================================================
BTP FINAL PROJECT SUBMISSION: README
================================================================================

PROJECT TITLE:
A Few-Shot Class Incremental Learning Method Using Graph Neural Networks
(Reproduction of ACHG-CLIP and Proposed RHG-CLIP Architecture)

STUDENT DETAILS:
Name: G Siddarth
Roll Number: S20240010080
Batch: BRP06
Institute: Indian Institute of Information Technology, Sri City (IIIT Sri City)

GUIDED BY:
Dr. Rajendra Prasath
Associate Professor, IIIT Sri City

================================================================================
1. OVERLEAF PROJECT LINKS (LINK SHARING ENABLED)
================================================================================

1. Presentation Slides Overleaf Link:
   https://www.overleaf.com/project/6b098cd0372c6a1bac739982/share#5bb1983cff9b4b093015412dc52f04bd6ca4f00614510421

2. Research Paper Overleaf Link:
   https://www.overleaf.com/project/6b098b77ae127b34362ffb21/share#0881e1e9fa73da43e59281fecbbd93d9e962f0c55363634c

Both links are active, viewable, and have link sharing enabled without login barriers.

================================================================================
2. PRESENTATION SLIDES & RESEARCH PAPER (SOURCE & COMPILED PDF)
================================================================================

- Presentation Slides (LaTeX Source):
  4_presentation/main.tex
- Presentation Slides (Compiled PDF):
  4_presentation/main.pdf  (13 slides, condensed Beamer deck)

- Research Paper (IEEE Conference LaTeX Source):
  3_paper/conference_101719.tex
- Research Paper (Compiled PDF):
  3_paper/conference_101719.pdf  (10 pages, complete camera-ready format)

================================================================================
3. PROJECT DESCRIPTION & KEY CONTRIBUTIONS
================================================================================

Few-Shot Class-Incremental Learning (FSCIL) requires a model to first learn base
classes from abundant data, then continually acquire novel classes from scarce
samples (N-way 5-shot) across sequential sessions without catastrophic forgetting
and without storing past raw data exemplars.

This project delivers:
1. A rigorous, faithful reproduction of the state-of-the-art ACHG-CLIP
   (Ma et al., IEEE Transactions on Image Processing, 2026) across 10 matched
   seeds on CIFAR-100, miniImageNet, and CUB-200-2011.
2. The identification of two fundamental geometric failure modes in ACHG-CLIP:
   - Euclidean Integration Mismatch: Flat Euler steps in HGN-EC cause state norm
     inflation (+51.4% over 200 steps), destroying spherical CLIP geometry.
   - Zero Angular Margin: Unconstrained cosine softmax leaves no angular room
     for novel few-shot classes, causing severe feature collisions.
3. Our proposed architecture: RHG-CLIP with three novel contributions:
   - R-HGN-EC: Riemannian Symplectic Integrator using tangent-space projection
     and geodesic retraction, achieving exact norm preservation (drift < 1e-6).
   - HAM-CR: Hyperspherical Angular-Margin Regularization during base training,
     compressing base variance and reserving angular space for novel classes.
   - Ref-KD: Reference-Anchored Knowledge Distillation pinning base prompt
     coordinates and text classifier directions with ZERO exemplar storage.

HEADLINE RESULTS (Averaged over 10 matched random seeds):
--------------------------------------------------------------------------------
Benchmark       | Metric          | ACHG-CLIP (Reprod.) | RHG-CLIP (Ours) | Gain
--------------------------------------------------------------------------------
CIFAR-100       | Mean Acc. (A)   | 81.80 ± 0.24%       | 87.55 ± 0.42%   | +5.75%
                | Forgetting (ΔPD)|  8.71 ± 0.65%       |  4.63 ± 0.95%   | -4.08%
--------------------------------------------------------------------------------
miniImageNet    | Mean Acc. (A)   | 84.08 ± 0.29%       | 91.42 ± 0.44%   | +7.34%
                | Forgetting (ΔPD)|  9.11 ± 0.61%       |  4.76 ± 0.90%   | -4.35%
--------------------------------------------------------------------------------
CUB-200-2011    | Mean Acc. (A)   | 66.93 ± 0.46%       | 71.56 ± 1.11%   | +4.63%
                | Forgetting (ΔPD)| 16.09 ± 1.24%       | 14.27 ± 1.73%   | -1.82%
--------------------------------------------------------------------------------
All improvements are statistically significant via paired t-test: p < 1e-6.

================================================================================
4. DATASET LINKS
================================================================================

The project benchmarks are evaluated on the three standard FSCIL datasets:

1. CIFAR-100:
   - Official Website: https://www.cs.toronto.edu/~kriz/cifar.html
   - Direct Archive: https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
   - Task Split: 60 base classes, 8 incremental sessions (5 classes/session, 5-shot).

2. miniImageNet:
   - Benchmark Reference: Matching Networks (Vinyals et al., NeurIPS 2016)
   - Kaggle Dataset Archive: https://www.kaggle.com/datasets/arjunashok33/miniimagenet
   - CEC Official Google Drive: https://drive.google.com/drive/folders/11LxZCQj2FRCs0JTsf_dafvTHqFn2yGSN
   - Task Split: 60 base classes, 8 incremental sessions (5 classes/session, 5-shot).

3. CUB-200-2011 (Caltech-UCSD Birds-200-2011):
   - Official Website: https://www.vision.caltech.edu/datasets/cub_200_2011/
   - Caltech Data Archive: https://data.caltech.edu/records/65de6-vp158
   - Direct Archive Download: https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz
   - Task Split: 100 base classes, 10 incremental sessions (10 classes/session, 5-shot).

================================================================================
5. DATASET EXTRACTION, PREPROCESSING & PREPARATION GUIDE
================================================================================

To allow any researcher to download raw archives from the official links above
and train models immediately without ambiguity, follow the preparation guide below.

All scripts expect datasets under a common data directory, defaulting to `./datasets`
(or passable via `--data_root <path>`).

--------------------------------------------------------------------------------
A. CIFAR-100
--------------------------------------------------------------------------------
Option 1 (Automated — Recommended):
No manual download or preprocessing required! The torchvision pipeline automatically
downloads and verifies CIFAR-100 into `<data_root>/cifar-100-python/` upon first run.

Option 2 (Manual download from direct link):
$ mkdir -p datasets
$ wget https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -P datasets/
$ tar -xzf datasets/cifar-100-python.tar.gz -C datasets/

Expected directory tree:
datasets/
└── cifar-100-python/
    ├── meta
    ├── train
    └── test

--------------------------------------------------------------------------------
B. miniImageNet (100 classes, 60,000 images total)
--------------------------------------------------------------------------------
1. Download `miniimagenet.zip` (from the Kaggle dataset link or CEC Google Drive).
2. Extract the archive into `datasets/miniimagenet/images`:
   $ mkdir -p datasets/miniimagenet
   $ unzip -q miniimagenet.zip -d datasets/miniimagenet/
   # If extracted folder is named 'mini_imagenet' or 'images', ensure images live at:
   # datasets/miniimagenet/images/<class_id>/*.jpg

Expected directory tree:
datasets/
└── miniimagenet/
    └── images/
        ├── n01440764/
        │   ├── n0144076400000001.jpg
        │   ├── n0144076400000002.jpg
        │   └── ... (600 images)
        ├── n01443537/
        └── ... (100 class folders, 600 images per class)

Preprocessing & Split Handling:
- No manual partitioning script is needed.
- `MiniImageNetDataset` in `data/datasets.py` utilizes `torchvision.datasets.ImageFolder`
  to automatically sort classes and image paths alphabetically.
- It deterministically assigns the first 500 images per class to the training pool
  and the remaining 100 images per class to the test evaluation pool, exactly
  replicating the standard benchmark protocol of Vinyals et al. and CEC.

--------------------------------------------------------------------------------
C. CUB-200-2011 (200 bird species, 11,788 images)
--------------------------------------------------------------------------------
1. Download `CUB_200_2011.tgz` directly from Caltech's data repository.
2. Extract the archive into `datasets/`:
   $ mkdir -p datasets
   $ tar -xzf CUB_200_2011.tgz -C datasets/

Expected directory tree:
datasets/
└── CUB_200_2011/
    ├── images/
    │   ├── 001.Black_footed_Albatross/
    │   │   ├── Black_Footed_Albatross_0001_796111.jpg
    │   │   └── ...
    │   ├── 002.Laysan_Albatross/
    │   └── ... (200 class folders)
    ├── images.txt              <- Image ID to relative file path mapping
    ├── train_test_split.txt    <- Official Caltech binary split (1=train, 0=test)
    └── classes.txt             <- Class ID to bird name mapping

Preprocessing & Split Handling:
- No conversion needed. `CUB200Dataset` in `data/datasets.py` directly parses
  the official `images.txt` and `train_test_split.txt` metadata to assign samples
  deterministically.

--------------------------------------------------------------------------------
D. Quick 5-Second Dataset Sanity Check
--------------------------------------------------------------------------------
Run this command from inside `1_reproduced_ACHG-CLIP` or `2_improved_RHG-CLIP`
to verify all dataset paths before training:

$ python -c "
import os
for name, p in [('CIFAR-100', 'datasets/cifar-100-python'),
                ('miniImageNet', 'datasets/miniimagenet/images'),
                ('CUB-200-2011', 'datasets/CUB_200_2011/images')]:
    print(f'[{os.path.exists(p)}] {name}: {p}')
"

================================================================================
6. BASELINE BENCHMARK COMPARISONS (Comp-FSCIL & CPE-CLIP)
================================================================================

To ensure total transparency and rigor, our benchmarks compare against the
primary state-of-the-art FSCIL methods:

1. Comp-FSCIL (ICML 2024 - Compositional FSCIL):
   - Paper Tables I & II report the official published benchmark values from
     Ma et al. (IEEE TIP 2026, Tables I & II) / Zou et al. (ICML 2024):
     * CIFAR-100:    Base 82.30%, Session 8 59.05%, Mean 68.96%, ΔPD 23.25%
     * miniImageNet: Base 84.00%, Session 8 60.61%, Mean 70.03%, ΔPD 23.39%
     * CUB-200-2011: Not included in Ma et al. (2026) Table III (archived
       standalone Kaggle runs are kept under Comp_FSCIL/results/).
   - All machine-readable per-session metrics are logged under:
     Comp_FSCIL/results/all_metrics_summary.json

2. CPE-CLIP (IEEE TIP / arXiv:2303.04277 - Continual Prompt Evolution):
   - Fully reproduced across all 3 datasets on Kaggle GPUs:
     * CIFAR-100:    Base 87.70%, Session 8 80.32%, Mean 83.53%, ΔPD  7.38%
     * miniImageNet: Base 89.97%, Session 8 81.70%, Mean 85.60%, ΔPD  8.27%
     * CUB-200-2011: Base 80.97%, Session 10 64.36%, Mean 70.52%, ΔPD 16.61%
   - All machine-readable metrics are logged under:
     CPE_CLIP/kaggle_results/all_metrics_summary.json

================================================================================
7. REPOSITORY DIRECTORY STRUCTURE
================================================================================

BTP_Project_final/
├── README.txt                     <- This submission guide and execution overview
├── README.md                      <- Markdown version of project documentation
├── 1_reproduced_ACHG-CLIP/        <- Source code of reproduced baseline ACHG-CLIP
│   ├── models/                    <- Model architecture (GIN, ACGA, HGN-EC, CLIP)
│   ├── training/                  <- Training loops and Lion optimizer
│   └── run_ttest_suite.py         <- 10-seed automated reproduction benchmark runner
├── 2_improved_RHG-CLIP/           <- Source code of proposed RHG-CLIP architecture
│   ├── models/hgn_ec/             <- Riemannian symplectic integrator (R-HGN)
│   ├── training/trainer.py        <- HAM-CR margin loss & Ref-KD distillation
│   └── run_ttest_suite.py         <- 10-seed automated RHG-CLIP benchmark runner
├── 3_paper/                       <- IEEE conference publication materials
│   ├── conference_101719.tex      <- Complete paper LaTeX source
│   ├── conference_101719.pdf      <- Compiled research paper PDF (10 pages)
│   └── figures/                   <- High-resolution plots, t-SNE, architecture
├── 4_presentation/                <- Presentation deck materials
│   ├── main.tex                   <- 13-slide condensed Beamer deck LaTeX source
│   ├── main.pdf                   <- Compiled presentation PDF (13 slides)
│   └── figures/                   <- Vector architecture diagrams and plots
├── 5_results_and_evidence/        <- Auditable experimental outputs and logs
│   ├── VERIFIED_METRICS.txt       <- Formatted text results of all 10 seeds
│   ├── VERIFIED_METRICS.json      <- Machine-readable raw metrics
│   ├── RESULTS_SUMMARY.md         <- Comprehensive results breakdown
│   └── verify_metrics.py          <- Audit script recomputing all paper numbers
├── Comp_FSCIL/                    <- Baseline comparison codebase (Comp-FSCIL ICML'24)
│   └── results/                   <- Per-dataset and combined benchmark summaries
└── CPE_CLIP/                      <- Baseline comparison codebase (CPE-CLIP)
    └── kaggle_results/            <- Kaggle execution logs and metrics summary

================================================================================
8. SETUP INSTRUCTIONS & ENVIRONMENT REQUIREMENTS
================================================================================

Prerequisites:
- OS: Linux (Ubuntu 20.04/22.04 recommended) or Windows 10/11
- Python: Version 3.10 or 3.11
- Hardware: NVIDIA GPU with CUDA 11.8+ and >= 16 GB VRAM (tested on RTX 4000 Ada / RTX 3090)

Step 1: Create and activate virtual environment
$ python -m venv venv
$ source venv/bin/activate        # On Windows: .\venv\Scripts\activate

Step 2: Install PyTorch with CUDA support
$ pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

Step 3: Install required dependencies
$ pip install transformers>=4.30.0 lion-pytorch>=0.1.2 timm>=0.9.0 \
              scikit-learn matplotlib pyyaml tqdm scipy

================================================================================
9. EXECUTION DETAILS & REPRODUCTION COMMANDS
================================================================================

1. Run the 10-Seed Benchmark Suite for RHG-CLIP (Ours):
   $ cd 2_improved_RHG-CLIP
   $ python run_ttest_suite.py \
         --datasets cifar100 miniimagenet cub200 \
         --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
         --base_epochs 3 --incremental_epochs 5

2. Run the 10-Seed Benchmark Suite for Reproduced ACHG-CLIP:
   $ cd 1_reproduced_ACHG-CLIP
   $ python run_ttest_suite.py \
         --datasets cifar100 miniimagenet cub200 \
         --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
         --base_epochs 3 --incremental_epochs 5

3. Re-verify and Audit All Statistics (Produces VERIFIED_METRICS.txt):
   $ cd 5_results_and_evidence
   $ python verify_metrics.py

4. Run the Full 24-Cell Component Ablation Study (Seed 42):
   $ cd 5_results_and_evidence
   $ python run_ablation_all_datasets.py

5. Compile the Presentation Slides:
   $ cd 4_presentation
   $ pdflatex -interaction=nonstopmode main.tex
   $ pdflatex -interaction=nonstopmode main.tex

6. Compile the Research Paper:
   $ cd 3_paper
   $ pdflatex -interaction=nonstopmode conference_101719.tex
   $ pdflatex -interaction=nonstopmode conference_101719.tex

================================================================================
10. AUDITABILITY AND RESULTS INTEGRITY
================================================================================
All reported values (means, standard deviations, paired t-test statistics,
p-values, Cohen's d, and ablation values) are strictly computed from raw JSON
evaluation checkpoints logged under */results_ttest/<dataset>/seed_<n>/.
Results are completely reproducible and verifiable via:
5_results_and_evidence/VERIFIED_METRICS.txt
================================================================================
