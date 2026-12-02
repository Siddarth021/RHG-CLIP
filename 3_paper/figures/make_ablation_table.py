#!/usr/bin/env python3
"""
make_ablation_table.py
======================
Emits the body of the ablation table (Table V) from the live ablation results,
so that the paper and the slide deck fill themselves in as runs complete.

A cell that has not been measured is written as an em-dash. Nothing is ever
estimated or interpolated.

Writes:
  figures/ablation_rows.tex        rows for the IEEE paper table
  figures/ablation_rows_deck.tex   rows for the beamer table (CUB-200 block)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working"
ARCH_DIR = {
    "improved": f"{ROOT}/new_experiments/exp1H_v5_unified",
    "reproduced": f"{ROOT}/ACHG-CLIP-REPRODUCED-FINAL",
}

DS_ORDER = [("cub200", "CUB-200"), ("cifar100", "CIFAR-100"), ("miniimagenet", "miniImageNet")]
CFGS = [("base", "\\ding{55}", "\\ding{55}"),
        ("acga_only", "\\ding{55}", "\\checkmark"),
        ("hgnec_only", "\\checkmark", "\\ding{55}"),
        ("full", "\\checkmark", "\\checkmark")]
ARCHS = [("reproduced", "reproduction"), ("improved", "RHG-CLIP")]

DASH = "---"


def _sessions(summary):
    if "session_accuracies" in summary:
        accs = list(summary["session_accuracies"])
    elif "Accuracy after every incremental session" in summary:
        d = summary["Accuracy after every incremental session"]
        accs = [d[str(k)] if str(k) in d else d[k] for k in range(len(d))]
    else:
        return None
    return [float(a) * 100.0 if float(a) <= 1.0 else float(a) for a in accs]


def load_cells():
    """Read every ablation cell straight from its own eval_summary.json.

    The sweep only writes its combined JSON once, at the very end, so reading
    that file reports stale results while the sweep is still in progress.
    """
    res = {}
    for arch, _ in ARCHS:
        res[arch] = {}
        for ds, _ in DS_ORDER:
            res[arch][ds] = {}
            for cid, _, _ in CFGS:
                p = os.path.join(ARCH_DIR[arch], "results_ttest", ds,
                                 f"ablation_{cid}", "eval_summary.json")
                # the `full` cell is the published configuration: fall back to
                # the matching seed run when the sweep has not copied it yet
                if not os.path.exists(p) and cid == "full":
                    p = os.path.join(ARCH_DIR[arch], "results_ttest", ds,
                                     "seed_42", "eval_summary.json")
                if not os.path.exists(p):
                    res[arch][ds][cid] = None
                    continue
                try:
                    with open(p) as fh:
                        accs = _sessions(json.load(fh))
                    res[arch][ds][cid] = None if not accs else {
                        "mean_accuracy": sum(accs) / len(accs),
                        "performance_drop": accs[0] - accs[-1],
                    }
                except Exception:
                    res[arch][ds][cid] = None
    return res


def cell(res, arch, ds, cid, key):
    try:
        v = res[arch][ds][cid]
        return f"{v[key]:.2f}" if v else DASH
    except (KeyError, TypeError):
        return DASH


def main():
    res = load_cells()

    # ---------------- paper rows ----------------
    out = []
    for di, (ds, label) in enumerate(DS_ORDER):
        out.append("\\multirow{8}{*}{%s}" % label)
        for ai, (arch, alabel) in enumerate(ARCHS):
            out.append(" & \\multirow{4}{*}{%s}" % alabel)
            for ci, (cid, hg, ac) in enumerate(CFGS):
                lead = "  " if ci == 0 else " &"
                mean = cell(res, arch, ds, cid, "mean_accuracy")
                pd = cell(res, arch, ds, cid, "performance_drop")
                out.append(f"{lead} & {hg} & {ac} & {mean} & {pd} \\\\")
            if ai == 0:
                out.append("\\cmidrule(lr){2-6}")
        if di != len(DS_ORDER) - 1:
            out.append("\\midrule")
    # Emit the COMPLETE tabular: \input inside an alignment breaks \noalign.
    table = ["\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{llccrr}",
             "\\toprule",
             "Dataset & Model & HGN-EC & ACGA & $\\bar{A}$ $\\uparrow$ "
             "& $\\Delta\\mathrm{PD}$ $\\downarrow$ \\\\",
             "\\midrule"] + out + ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "ablation_table.tex"), "w") as fh:
        fh.write("\n".join(table) + "\n")

    # ---------------- deck table: 4 configs x 3 benchmarks, both architectures --
    names = {"base": "Base (neither)", "acga_only": "w/ ACGA only",
             "hgnec_only": "w/ HGN-EC only", "full": "Full model"}
    deck = []
    for cid, hg, ac in CFGS:
        row = [names[cid]]
        for arch, _ in ARCHS:
            for ds, _ in [("cifar100", ""), ("miniimagenet", ""), ("cub200", "")]:
                v = cell(res, arch, ds, cid, "mean_accuracy")
                # bold the best configuration within each architecture/dataset column
                col = [cell(res, arch, ds, c, "mean_accuracy") for c, _, _ in CFGS]
                nums = [float(x) for x in col if x != DASH]
                if v != DASH and nums and abs(float(v) - max(nums)) < 1e-9:
                    v = "\\textbf{%s}" % v
                row.append(v)
        deck.append(" & ".join(row) + " \\\\")

    deck_tab = ["\\begin{tabular}{l|ccc|ccc}",
                "\\hline",
                "& \\multicolumn{3}{c|}{\\textbf{ACHG-CLIP reproduction}}",
                "& \\multicolumn{3}{c}{\\textbf{RHG-CLIP (ours)}} \\\\",
                "\\textbf{Configuration} & CIFAR & mini & CUB "
                "& CIFAR & mini & CUB \\\\",
                "\\hline"] + deck + ["\\hline", "\\end{tabular}"]
    with open(os.path.join(HERE, "ablation_table_deck.tex"), "w") as fh:
        fh.write("\n".join(deck_tab) + "\n")

    done = sum(1 for a, _ in ARCHS for d, _ in DS_ORDER for c, _, _ in CFGS
               if cell(res, a, d, c, "mean_accuracy") != DASH)
    print(f"[ok] ablation rows written — {done}/24 cells measured")
    return 0


if __name__ == "__main__":
    sys.exit(main())
