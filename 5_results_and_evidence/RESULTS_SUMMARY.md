# Results Summary — RHG-CLIP vs. ACHG-CLIP

**Generated from:** `VERIFIED_METRICS.json` (10-seed main results) and the live
ablation cell records (`*/results_ttest/<dataset>/ablation_*/eval_summary.json`).
Every number below traces back to one of those files — nothing here is
transcribed from a markdown summary written earlier in the project. Re-run
`verify_metrics.py` and `make_ablation_table.py` to reproduce this file from
scratch at any time.

**Matched seeds (n=10):** `42, 100, 2023, 2024, 777, 888, 999, 1234, 4321, 5555`

---

## 1. Headline Comparison

Mean accuracy \(\bar{A}\) and performance drop \(\Delta\mathrm{PD}\) (base session
accuracy minus last-session accuracy — lower is better), averaged over the 10
matched seeds.

| Benchmark | Published (ACHG-CLIP) | Our reproduction | **RHG-CLIP (ours)** |
|---|---:|---:|---:|
| CIFAR-100 — mean acc. | 82.30 | 81.80 ± 0.24 | **87.55 ± 0.42** |
| CIFAR-100 — ΔPD ↓ | 9.72 | 8.71 ± 0.65 | **4.63 ± 0.95** |
| miniImageNet — mean acc. | 85.05 | 84.08 ± 0.29 | **91.42 ± 0.44** |
| miniImageNet — ΔPD ↓ | 8.42 | 9.11 ± 0.61 | **4.76 ± 0.90** |
| CUB-200-2011 — mean acc. | 69.54 | 66.93 ± 0.46 | **71.56 ± 1.11** |
| CUB-200-2011 — ΔPD ↓ | 17.67 | 16.09 ± 1.24 | **14.27 ± 1.73** |

## 2. Session-by-Session Accuracy (10-Seed Mean ± SD)

### CIFAR-100 (9 sessions)

| Method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Mean ↑ | ΔPD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ACHG-CLIP (paper) | 88.02 | 85.89 | 84.69 | 81.81 | 81.23 | 81.02 | 80.34 | 79.38 | 78.30 | 82.30 | 9.72 |
| CPE-CLIP [30] (paper) | 87.75 | 84.57 | 83.65 | 81.56 | 81.19 | 80.86 | 79.74 | 78.89 | 77.80 | 81.78 | 9.95 |
| ACHG-CLIP (our reproduction) | 86.84 | 85.12 | 83.93 | 81.42 | 80.72 | 80.54 | 80.26 | 79.31 | 78.13 | 81.80 | 8.71 |
| **RHG-CLIP (ours)** | **89.98** | **89.44** | **88.74** | **88.11** | **87.30** | **86.72** | **86.36** | **85.92** | **85.34** | **87.55** | **4.63** |

95% CI on mean accuracy — reproduction: [81.63, 81.98]; RHG-CLIP: [87.25, 87.85].

### miniImageNet (9 sessions)

| Method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Mean ↑ | ΔPD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ACHG-CLIP (paper) | 90.28 | 88.77 | 86.13 | 85.05 | 85.32 | 83.25 | 82.50 | 82.33 | 81.86 | 85.05 | 8.42 |
| CPE-CLIP [30] (paper) | 89.62 | 88.12 | 86.16 | 85.57 | 85.26 | 83.70 | 82.32 | 81.74 | 81.16 | 84.85 | 8.46 |
| ACHG-CLIP (our reproduction) | 89.08 | 87.42 | 85.31 | 84.68 | 84.25 | 83.16 | 81.50 | 81.30 | 79.96 | 84.08 | 9.11 |
| **RHG-CLIP (ours)** | **93.72** | **93.23** | **92.35** | **92.00** | **91.50** | **91.15** | **90.37** | **89.51** | **88.96** | **91.42** | **4.76** |

95% CI on mean accuracy — reproduction: [83.87, 84.29]; RHG-CLIP: [91.10, 91.74].

### CUB-200-2011 (11 sessions)

| Method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Mean ↑ | ΔPD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ACHG-CLIP (paper) | 80.80 | 76.58 | 75.13 | 70.14 | 70.03 | 68.96 | 66.80 | 66.22 | 64.46 | 62.70 | 63.13 | 69.54 | 17.67 |
| CPE-CLIP [30] (paper) | 80.56 | 76.61 | 74.40 | 70.47 | 69.83 | 68.89 | 65.84 | 65.44 | 63.45 | 62.61 | 62.84 | 69.18 | 17.72 |
| ACHG-CLIP (our reproduction) | 77.07 | 73.32 | 71.67 | 67.46 | 67.27 | 66.92 | 64.73 | 63.89 | 62.00 | 60.98 | 60.98 | 66.93 | 16.09 |
| **RHG-CLIP (ours)** | **79.46** | **77.56** | **75.31** | **73.66** | **71.90** | **70.77** | **70.10** | **68.93** | **67.78** | **66.45** | **65.19** | **71.56** | **14.27** |

95% CI on mean accuracy — reproduction: [66.60, 67.27]; RHG-CLIP: [70.76, 72.35].

## 3. Statistical Significance (Paired and One-Sample t-Tests, α = 0.05)

| Dataset | Test | t | p | Effect |
|---|---|---:|---:|---|
| CIFAR-100 | RHG-CLIP vs. our reproduction (paired, matched seeds) | +51.47 | 1.98e-12 | mean gain +5.74 pts, Cohen's d=16.28 |
| CIFAR-100 | RHG-CLIP vs. published mean (one-sample) | +39.67 | 2.04e-11 | diff +5.25 pts |
| CIFAR-100 | our reproduction vs. published mean (one-sample) | -6.46 | 1.17e-04 | diff -0.49 pts |
| miniImageNet | RHG-CLIP vs. our reproduction (paired, matched seeds) | +57.91 | 6.88e-13 | mean gain +7.35 pts, Cohen's d=18.31 |
| miniImageNet | RHG-CLIP vs. published mean (one-sample) | +45.68 | 5.78e-12 | diff +6.37 pts |
| miniImageNet | our reproduction vs. published mean (one-sample) | -10.56 | 2.27e-06 | diff -0.98 pts |
| CUB-200-2011 | RHG-CLIP vs. our reproduction (paired, matched seeds) | +14.04 | 2.00e-07 | mean gain +4.62 pts, Cohen's d=4.44 |
| CUB-200-2011 | RHG-CLIP vs. published mean (one-sample) | +5.73 | 2.84e-04 | diff +2.02 pts |
| CUB-200-2011 | our reproduction vs. published mean (one-sample) | -17.73 | 2.62e-08 | diff -2.61 pts |

All differences are significant at α = 0.05. The **paired** test (matched seeds,
same training protocol) is the primary evidence for RHG-CLIP's improvement; the
**one-sample** tests compare against the single published scalar and carry no seed
variance of their own. These two tests are frequently conflated in earlier project
notes — they are kept distinct here.

## 4. Ablation Study — All 24 Configurations

Two inherited graph components (ACGA, HGN-EC) switched on/off independently,
extended from the original paper's CUB-200-only design to all three benchmarks,
for both architectures (seed 42).

| Dataset | Model | HGN-EC | ACGA | Mean ↑ | ΔPD ↓ |
|---|---|:-:|:-:|---:|---:|
| CIFAR-100 | ACHG-CLIP reproduction — neither | ✗ | ✗ | 81.82 | 8.55 |
| CIFAR-100 | ACHG-CLIP reproduction — w/ ACGA only | ✗ | ✓ | 81.65 | 9.03 |
| CIFAR-100 | ACHG-CLIP reproduction — w/ HGN-EC only | ✓ | ✗ | 81.48 | 8.51 |
| CIFAR-100 | ACHG-CLIP reproduction — **full model** | ✓ | ✓ | **81.83** | 7.84 |
| CIFAR-100 | **RHG-CLIP** — neither | ✗ | ✗ | 86.95 | 4.62 |
| CIFAR-100 | **RHG-CLIP** — w/ ACGA only | ✗ | ✓ | 86.71 | 4.67 |
| CIFAR-100 | **RHG-CLIP** — w/ HGN-EC only | ✓ | ✗ | 87.36 | 3.82 |
| CIFAR-100 | **RHG-CLIP** — **full model** | ✓ | ✓ | **87.75** | 4.15 |
| miniImageNet | ACHG-CLIP reproduction — neither | ✗ | ✗ | 84.00 | 9.59 |
| miniImageNet | ACHG-CLIP reproduction — w/ ACGA only | ✗ | ✓ | 84.17 | 8.78 |
| miniImageNet | ACHG-CLIP reproduction — w/ HGN-EC only | ✓ | ✗ | 84.43 | 9.05 |
| miniImageNet | ACHG-CLIP reproduction — **full model** | ✓ | ✓ | **84.51** | 8.14 |
| miniImageNet | **RHG-CLIP** — neither | ✗ | ✗ | 91.32 | 3.55 |
| miniImageNet | **RHG-CLIP** — w/ ACGA only | ✗ | ✓ | 90.24 | 3.29 |
| miniImageNet | **RHG-CLIP** — w/ HGN-EC only | ✓ | ✗ | 91.57 | 3.70 |
| miniImageNet | **RHG-CLIP** — **full model** | ✓ | ✓ | **91.77** | 3.98 |
| CUB-200-2011 | ACHG-CLIP reproduction — neither | ✗ | ✗ | 66.30 | 16.55 |
| CUB-200-2011 | ACHG-CLIP reproduction — w/ ACGA only | ✗ | ✓ | 66.32 | 17.03 |
| CUB-200-2011 | ACHG-CLIP reproduction — w/ HGN-EC only | ✓ | ✗ | 67.02 | 16.21 |
| CUB-200-2011 | ACHG-CLIP reproduction — **full model** | ✓ | ✓ | **67.25** | 16.54 |
| CUB-200-2011 | **RHG-CLIP** — neither | ✗ | ✗ | 70.61 | 16.31 |
| CUB-200-2011 | **RHG-CLIP** — w/ ACGA only | ✗ | ✓ | **71.80** | 17.23 |
| CUB-200-2011 | **RHG-CLIP** — w/ HGN-EC only | ✓ | ✗ | 71.77 | 15.89 |
| CUB-200-2011 | **RHG-CLIP** — **full model** | ✓ | ✓ | 71.46 | 15.36 |

**Reading the table:** the full model is the most accurate configuration in 5 of
the 6 architecture×dataset columns. The two exceptions are notable rather than
contradictory: on CIFAR-100 the reproduction's full-vs-baseline gap is only 0.01
points (81.83 vs. 81.82) — those four configurations are effectively tied; and on
fine-grained CUB-200, RHG-CLIP's single-component variants edge ahead on mean
accuracy (71.80, 71.77 vs. 71.46) while the full model still gives the lowest
forgetting of the four (ΔPD 15.36 vs. 16.31 / 17.23 / 15.89).

---

## 5. Source Files

| File | Produces |
|---|---|
| `verify_metrics.py` | `VERIFIED_METRICS.json` / `.txt` — Section 1–3 of this file |
| `run_ablation_all_datasets.py` | the 24 ablation cells behind Section 4 |
| `finalize_ablation.sh` | rebuilds the paper, the deck and this summary together |

**Note on regenerating:** `verify_metrics.py` and `make_ablation_table.py`
read their source `eval_summary.json` files from the live project tree
(`FSCIL_working/...`), not from this bundle, since the bundle deliberately
excludes the multi-gigabyte checkpoint/result trees those scripts walk. Re-run
them from the original project directory, not from inside `BTP_Project_final/`,
to regenerate this file from scratch.
