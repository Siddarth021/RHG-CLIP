#!/usr/bin/env python3
"""
run_ablation_all_datasets.py
=============================
Extends the paper's Table V ablation design (Section V.F) from CUB-200 only to
ALL THREE FSCIL benchmarks: CIFAR-100, miniImageNet and CUB-200.

The four component configurations are exactly those of the published Table V:
    1. base        : w/o HGN-EC, w/o ACGA   (GIN + learnable prompts alone)
    2. acga_only   : w/  ACGA,   w/o HGN-EC
    3. hgnec_only  : w/  HGN-EC, w/o ACGA
    4. full        : w/  both                (complete model)

Both architectures are ablated:
    - ACHG-CLIP-REPRODUCED-FINAL  (faithful reproduction)
    - exp1H_v5_unified / RHG-CLIP (improved)

Execution is STRICTLY SEQUENTIAL (single GPU). Already-completed cells are
reused, never recomputed and never overwritten:
    - an existing ablation_<cfg>/eval_summary.json is loaded as-is
    - the `full` cell reuses the matching seed_<SEED>/eval_summary.json, which
      is the identical configuration (verified: TrainerConfig defaults for
      lambda_recon/lambda_adv/lambda_energy are 0.04/0.04/0.04, the same values
      the full config passes explicitly)

Protocol matches the published 10-seed runs exactly:
    base_epochs=3, incremental_epochs=5, incremental_batch_size=4,
    base_batch_size=4 (cub200) / 32 (cifar100, miniimagenet) for the improved
    model; reproduced model uses its own default base batch size.
    Optimizer Lion, lr=3.25e-4.

Outputs
-------
  <arch_dir>/results_ttest/<dataset>/ablation_<cfg>/eval_summary.json   (per cell)
  <IMPROVED_DIR>/results_ttest/ablation_all_datasets.json               (combined)
  <IMPROVED_DIR>/ablation_all_datasets_progress.json                    (live progress)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
REPRO_DIR = os.path.join(ROOT_DIR, "1_reproduced_ACHG-CLIP")
IMPROVED_DIR = os.path.join(ROOT_DIR, "2_improved_RHG-CLIP")
PYTHON_BIN = sys.executable

DATASETS = ["cifar100", "miniimagenet", "cub200"]

IMPROVED_SCRIPTS = {
    "cifar100": "run_cifar100.py",
    "miniimagenet": "run_mini_imagenet.py",
    "cub200": "run_cub200.py",
}

# Official Table V ground truth (CUB-200) from Ma et al., IEEE TIP 2026.
# Kept for reference/reporting only; never used as a substitute for a real run.
PAPER_TABLE_V_CUB200 = {
    "base": {"sessions": [79.47, 75.72, 74.17, 69.42, 68.98, 67.81, 65.75, 64.76, 62.68, 62.35, 61.57],
             "mean": 68.43, "pd": 17.90},
    "acga_only": {"sessions": [78.84, 73.31, 71.08, 65.13, 64.70, 64.63, 63.20, 61.56, 60.41, 59.48, 59.84],
                  "mean": 65.65, "pd": 19.00},
    "hgnec_only": {"sessions": [77.65, 73.50, 71.55, 66.52, 67.13, 66.57, 64.37, 63.67, 61.24, 60.03, 60.13],
                   "mean": 66.58, "pd": 17.52},
    "full": {"sessions": [80.80, 76.58, 75.13, 70.14, 70.03, 68.96, 66.80, 66.22, 64.46, 62.70, 63.13],
             "mean": 69.54, "pd": 17.67},
}

# Loss-weight settings per configuration.
#   improved: --lambda_recon / --lambda_adv / --lambda_energy
#   reproduced: --acga_weight / --energy_weight
CONFIGS = [
    {"id": "base",       "label": "Base (w/o HGN-EC, w/o ACGA)", "hgnec": False, "acga": False,
     "imp": (0.0, 0.0, 0.0),    "rep": (0.0, 0.0)},
    {"id": "acga_only",  "label": "w/ ACGA only",                "hgnec": False, "acga": True,
     "imp": (0.04, 0.04, 0.0),  "rep": (0.04, 0.0)},
    {"id": "hgnec_only", "label": "w/ HGN-EC only",              "hgnec": True,  "acga": False,
     "imp": (0.0, 0.0, 0.04),   "rep": (0.0, 0.04)},
    {"id": "full",       "label": "Full Model",                  "hgnec": True,  "acga": True,
     "imp": (0.04, 0.04, 0.04), "rep": (0.04, 0.04)},
]

PROGRESS_PATH = os.path.join(IMPROVED_DIR, "ablation_all_datasets_progress.json")
COMBINED_PATH = os.path.join(IMPROVED_DIR, "results_ttest", "ablation_all_datasets.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def normalize_summary(summary: dict):
    """Return (sessions_pct, base, last, mean, pd) from either summary schema."""
    if "session_accuracies" in summary:
        accs = list(summary["session_accuracies"])
    elif "Accuracy after every incremental session" in summary:
        d = summary["Accuracy after every incremental session"]
        accs = [d[str(k)] if str(k) in d else d[k] for k in range(len(d))]
    else:
        raise ValueError(f"no session accuracies in summary; keys={list(summary)}")

    # Both schemas occur: fractions in [0,1] (improved) and percentages (reproduced).
    accs = [float(a) * 100.0 if float(a) <= 1.0 else float(a) for a in accs]
    base, last = accs[0], accs[-1]
    return accs, base, last, sum(accs) / len(accs), base - last


def load_cell(path: str):
    with open(path) as fh:
        return normalize_summary(json.load(fh))


def write_progress(state: dict) -> None:
    with open(PROGRESS_PATH, "w") as fh:
        json.dump(state, fh, indent=2)


def improved_cmd(dataset: str, cfg: dict, seed: int, out_dir: str, base_epochs: int, inc_epochs: int):
    recon, adv, energy = cfg["imp"]
    base_bs = 4 if dataset == "cub200" else 32
    return [
        PYTHON_BIN, os.path.join(IMPROVED_DIR, IMPROVED_SCRIPTS[dataset]),
        "--seed", str(seed),
        "--base_epochs", str(base_epochs),
        "--incremental_epochs", str(inc_epochs),
        "--base_batch_size", str(base_bs),
        "--incremental_batch_size", "4",
        "--lambda_recon", str(recon),
        "--lambda_adv", str(adv),
        "--lambda_energy", str(energy),
        "--output_dir", out_dir,
    ]


def reproduced_cmd(dataset: str, cfg: dict, seed: int, out_dir: str, base_epochs: int, inc_epochs: int):
    acga_w, energy_w = cfg["rep"]
    return [
        PYTHON_BIN, os.path.join(REPRO_DIR, "train_achg_official.py"),
        "--dataset", dataset,
        "--seed", str(seed),
        "--optimizer", "lion",
        "--lr", "0.000325",
        "--base_epochs", str(base_epochs),
        "--incremental_epochs", str(inc_epochs),
        "--incremental_batch_size", "4",
        "--acga_weight", str(acga_w),
        "--energy_weight", str(energy_w),
        "--output_dir", out_dir,
        "--device", "cuda",
    ]


def run_cell(arch: str, dataset: str, cfg: dict, seed: int, args, state: dict):
    """Run (or reuse) one ablation cell. Returns the normalized tuple or None."""
    arch_dir = IMPROVED_DIR if arch == "improved" else REPRO_DIR
    out_dir = os.path.join(arch_dir, "results_ttest", dataset, f"ablation_{cfg['id']}")
    summary_path = os.path.join(out_dir, "eval_summary.json")
    key = f"{arch}/{dataset}/{cfg['id']}"

    # 1. Already computed -> reuse verbatim.
    if os.path.exists(summary_path):
        log(f"[REUSE] {key} <- existing {summary_path}")
        state["cells"][key] = {"status": "reused", "source": summary_path}
        write_progress(state)
        return load_cell(summary_path)

    # 2. `full` is the published configuration -> reuse the matching seed run.
    if cfg["id"] == "full":
        seed_summary = os.path.join(arch_dir, "results_ttest", dataset, f"seed_{seed}", "eval_summary.json")
        if os.path.exists(seed_summary):
            os.makedirs(out_dir, exist_ok=True)
            shutil.copy2(seed_summary, summary_path)
            log(f"[REUSE-FULL] {key} <- {seed_summary}")
            state["cells"][key] = {"status": "reused_from_seed", "source": seed_summary}
            write_progress(state)
            return load_cell(summary_path)

    # 3. Train.
    os.makedirs(out_dir, exist_ok=True)
    cmd = (improved_cmd if arch == "improved" else reproduced_cmd)(
        dataset, cfg, seed, out_dir, args.base_epochs, args.incremental_epochs)

    log(f"[RUN] {key}")
    log(f"       {' '.join(cmd)}")
    state["cells"][key] = {"status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    state["current"] = key
    write_progress(state)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=arch_dir)
    elapsed = (time.time() - t0) / 60.0

    if proc.returncode != 0 or not os.path.exists(summary_path):
        log(f"[FAIL] {key} rc={proc.returncode} after {elapsed:.1f} min")
        state["cells"][key] = {"status": "failed", "returncode": proc.returncode,
                               "minutes": round(elapsed, 2)}
        write_progress(state)
        return None

    log(f"[DONE] {key} in {elapsed:.1f} min")
    state["cells"][key] = {"status": "completed", "minutes": round(elapsed, 2)}
    write_progress(state)
    return load_cell(summary_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Table V ablation across all 3 FSCIL benchmarks")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--architectures", nargs="+", default=["improved", "reproduced"],
                    choices=["improved", "reproduced"],
                    help="Order matters; 'improved' first fills the paper's primary table.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for all ablation cells (42 matches the existing CUB-200 ablation).")
    ap.add_argument("--base_epochs", type=int, default=3)
    ap.add_argument("--incremental_epochs", type=int, default=5)
    args = ap.parse_args()

    state = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "datasets": args.datasets,
        "architectures": args.architectures,
        "protocol": {"base_epochs": args.base_epochs,
                     "incremental_epochs": args.incremental_epochs,
                     "incremental_batch_size": 4,
                     "optimizer": "lion", "lr": 0.000325},
        "current": None,
        "cells": {},
    }

    log("=" * 78)
    log("TABLE V ABLATION - ALL 3 BENCHMARKS - SEQUENTIAL SINGLE-GPU EXECUTION")
    log(f"architectures={args.architectures} datasets={args.datasets} seed={args.seed}")
    log("=" * 78)
    write_progress(state)

    results: dict = {}
    for arch in args.architectures:
        results[arch] = {}
        for dataset in args.datasets:
            results[arch][dataset] = {}
            for cfg in CONFIGS:
                cell = run_cell(arch, dataset, cfg, args.seed, args, state)
                if cell is None:
                    results[arch][dataset][cfg["id"]] = None
                    continue
                accs, base, last, mean, pd = cell
                results[arch][dataset][cfg["id"]] = {
                    "label": cfg["label"],
                    "hgnec": cfg["hgnec"], "acga": cfg["acga"],
                    "sessions": [round(a, 2) for a in accs],
                    "base_accuracy": round(base, 2),
                    "final_accuracy": round(last, 2),
                    "mean_accuracy": round(mean, 2),
                    "performance_drop": round(pd, 2),
                }
                log(f"       -> mean={mean:.2f}  PD={pd:.2f}")

    state["current"] = None
    state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_progress(state)

    os.makedirs(os.path.dirname(COMBINED_PATH), exist_ok=True)
    with open(COMBINED_PATH, "w") as fh:
        json.dump({
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seed": args.seed,
            "protocol": state["protocol"],
            "paper_table_v_cub200": PAPER_TABLE_V_CUB200,
            "results": results,
        }, fh, indent=2)

    log(f"Combined results written to {COMBINED_PATH}")

    failed = [k for k, v in state["cells"].items() if v.get("status") == "failed"]
    if failed:
        log(f"FAILED CELLS ({len(failed)}): {failed}")
        return 1
    log("All ablation cells complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
