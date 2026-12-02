#!/usr/bin/env bash
# finalize_ablation.sh
# =====================
# Run this once the ablation sweep has finished (or at any point — it simply
# uses whatever cells have been measured so far and leaves the rest blank).
#
# It regenerates the ablation table and figure from
#   .../exp1H_v5_unified/results_ttest/ablation_all_datasets.json
# then rebuilds both the paper and the slide deck.
#
#   bash finalize_ablation.sh
#
set -euo pipefail

ROOT="/home/aidslab/Desktop/Madhu_codes/FSCIL"
PAPER="$ROOT/IEEE_Conference_Template__7_"
DECK="$ROOT/RHG_CLIP_ppt/btp_siddarth"
BUNDLE="$ROOT/BTP_Project_final"
PY="$ROOT/venv/bin/python"

echo "==> regenerating ablation table + figure from measured cells"
python3 "$PAPER/figures/make_ablation_table.py"
"$PY" "$PAPER/figures/make_result_figures.py"

echo "==> syncing generated assets into the deck"
cp "$PAPER/figures/ablation_table_deck.tex" "$DECK/figures/"

echo "==> rebuilding the paper"
cd "$PAPER"
pdflatex -interaction=nonstopmode conference_101719.tex >/dev/null
pdflatex -interaction=nonstopmode conference_101719.tex >/dev/null
echo "    paper: $(pdfinfo conference_101719.pdf | awk '/Pages/{print $2}') pages, \
$(grep -cE '^!' conference_101719.log) errors"

echo "==> rebuilding the deck"
cd "$DECK"
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
echo "    deck:  $(pdfinfo main.pdf | awk '/Pages/{print $2}') pages, \
$(grep -cE '^!' main.log) errors"

echo "==> refreshing the submission bundle"
rsync -a --delete \
      --exclude='*.aux' --exclude='*.log' --exclude='*.out' --exclude='*.nav' \
      --exclude='*.snm' --exclude='*.toc' --exclude='*.vrb' --exclude='__pycache__' \
      --exclude='fig1.png' --exclude='IEEEtran_HOWTO.pdf' \
      "$PAPER/" "$BUNDLE/3_paper/"
rsync -a \
      --exclude='*.aux' --exclude='*.log' --exclude='*.out' --exclude='*.nav' \
      --exclude='*.snm' --exclude='*.toc' --exclude='*.vrb' --exclude='__pycache__' \
      --exclude='paper_tsne.png' --exclude='reproduced_tsne.png' \
      --exclude='fig_architecture.png' \
      "$DECK/" "$BUNDLE/4_presentation/"

echo
echo "Done. Ablation cells measured so far:"
python3 "$PAPER/figures/make_ablation_table.py" | tail -1
