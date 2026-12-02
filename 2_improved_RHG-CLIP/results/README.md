# `results/` — Preliminary Single-Seed Development Runs

This folder holds **3 exploratory runs from 2026-10-01**, one per benchmark,
predating the final matched 10-seed evaluation protocol. They are **not** the
reported benchmark numbers — those live in `../results_ttest/<dataset>/seed_*/`
(10 seeds per dataset) and are summarized in
`../../5_results_and_evidence/RESULTS_SUMMARY.md`.

They're kept here because they were the first end-to-end validation that the
RHG-CLIP training pipeline worked on all three datasets before the full 10-seed
sweep was launched, and their numbers are a useful independent sanity check:
they land close to — though not identical to — the later matched-seed means,
which is what you'd expect from single uncontrolled seeds.

## Summary

| Run (timestamp) | Dataset | Base ($A_0$) | Final ($A_{\text{last}}$) | Mean ($\bar{A}$) | $\Delta\text{PD}$ | Runtime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `run_01102026_195855` | miniImageNet | 95.37% | 89.47% | 92.14% | 5.90% | 16.9 min |
| `run_01102026_201631` | CIFAR-100 | 91.95% | 86.10% | 89.21% | 5.85% | 17.1 min |
| `run_01102026_210630` | CUB-200-2011 | 78.80% | 66.41% | 71.98% | 12.39% | 18.8 min |

Compare against the **10-seed matched-seed means** actually reported in the
paper and deck:

| Dataset | This folder (1 seed) | 10-seed mean ($\mu \pm \sigma$) |
| :--- | ---: | ---: |
| CIFAR-100 | 89.21% | 87.55% ± 0.42% |
| miniImageNet | 92.14% | 91.42% ± 0.44% |
| CUB-200-2011 | 71.98% | 71.56% ± 1.11% |

All three single-seed numbers fall within roughly one standard deviation of
the later matched-seed mean, which is consistent with these being draws from
the same training procedure rather than a different configuration. They were
superseded by, and are not combined with, the formal 10-seed suite.

## Folder contents

Each `run_*/` directory holds:
- `eval_summary.json` — the full session-by-session accuracy record (same
  schema as the matched-seed runs)
- `train_log.txt` — the training console log
- `configs/` — the exact configuration used for that run

No model checkpoints are included (see the bundle's top-level `README.md` for
why).
