#!/usr/bin/env bash
# run_all_seeds.sh
# Multi-dataset, multi-seed orchestration script for Improved RHG-CLIP (exp1H_v5_unified).
# Evaluates exact matched 10 seeds: [42, 100, 2023, 2024, 777, 888, 999, 1234, 4321, 5555]
# across all 3 datasets: CIFAR-100, miniImageNet, and CUB-200.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="/home/aidslab/Desktop/Madhu_codes/FSCIL/venv/bin/python"

echo "========================================================================"
echo " RHG-CLIP MULTI-SEED & STUDENT'S t-TEST PIPELINE ORCHESTRATOR"
echo " Time: $(date)"
echo " Directory: $SCRIPT_DIR"
echo " Python: $PYTHON_BIN"
echo "========================================================================"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching full multi-seed suite across CIFAR-100, miniImageNet, and CUB-200..."
"$PYTHON_BIN" run_ttest_suite.py \
    --datasets cifar100 miniimagenet cub200 \
    --seeds 42 100 2023 2024 777 888 999 1234 4321 5555 \
    --base_epochs 3 \
    --incremental_epochs 5 \
    --skip_existing \
    >> ttest_suite_execution.log 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Full multi-seed evaluation completed successfully!"
