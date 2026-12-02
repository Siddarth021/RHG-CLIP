#!/usr/bin/env bash
# Unified Execution Script for RHG-CLIP
# Usage:
#   ./run_all.sh cifar100
#   ./run_all.sh miniimagenet
#   ./run_all.sh cub200
#   ./run_all.sh all

set -e

DATASET=${1:-cub200}
VENV_PYTHON="/home/aidslab/Desktop/Madhu_codes/FSCIL/venv/bin/python"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"

echo "========================================================================"
echo "RHG-CLIP: Unified Cross-Dataset Few-Shot Incremental Learning"
echo "Dataset Target: $DATASET"
echo "Python: $VENV_PYTHON"
echo "Directory: $SCRIPT_DIR"
echo "========================================================================"

"$VENV_PYTHON" unified_runner.py --dataset "$DATASET" "${@:2}"
