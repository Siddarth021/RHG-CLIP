#!/usr/bin/env python3
"""Emit LaTeX rows (mean +/- std over seeds) and the paired t-test table from
VERIFIED_METRICS.json.  Output: results_rows.tex (included by the paper)."""
import json, os, numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, "..", "..", "5_results_and_evidence", "VERIFIED_METRICS.json")))
DS = [("cifar100", "CIFAR-100"), ("miniimagenet", "miniImageNet"), ("cub200", "CUB-200-2011")]


def per_seed_means(e):
    ps = e["per_seed"]
    out = {}
    for s, v in ps.items():
        sess = v if isinstance(v, list) else v.get("sessions", v.get("session_accuracies"))
        out[int(s)] = float(np.mean(sess))
    return out


def cell(m, s, bold):
    num = rf"\mathbf{{{m:.2f}}}" if bold else f"{m:.2f}"
    return rf"${num}{{\scriptstyle\pm{s:.2f}}}$"


def row(name, e, bold=False):
    cells = []
    for m, s in zip(e["session_mean"], e["session_std"]):
        cells.append(cell(m, s, bold))
    for key in ("mean_accuracy", "performance_drop"):
        d = e[key]
        cells.append(cell(d["mean"], d["std"], bold))
    return name + " & " + " & ".join(cells) + r" \\"


for ds, _ in DS:
    d = M["datasets"][ds]
    txt = "\n".join([row("ACHG-CLIP (our reproduction)", d["reproduced"]), r"\midrule",
                     row(r"\textbf{RHG-CLIP (ours)}", d["improved"], bold=True)]) + "\n"
    if ds == "cub200":  # CPE-CLIP (80.56) is best on the base session
        txt = txt.replace(r"$\mathbf{79.46}{\scriptstyle\pm1.92}$", r"$79.46{\scriptstyle\pm1.92}$")
    open(os.path.join(HERE, f"rows_{ds}.tex"), "w", newline="\n").write(txt.rstrip().removesuffix("\\\\").rstrip() + "\n")  # caller adds the final row break

# t-test table
lines = []
for ds, name in DS:
    d = M["datasets"][ds]
    t = d["tests"]["paired_improved_vs_reproduced"]
    a = np.array([per_seed_means(d["improved"])[s] for s in t["seeds"]])
    b = np.array([per_seed_means(d["reproduced"])[s] for s in t["seeds"]])
    diff = a - b
    n = len(diff)
    tt, p = t["t"], t["p"]  # unrounded values from verify_metrics.py
    se = diff.std(ddof=1) / np.sqrt(n)
    h = sps.t.ppf(0.975, n - 1) * se
    assert abs(sps.ttest_rel(a, b)[0] - tt) < 0.1
    pe = f"{p:.2e}".split("e")
    ps = rf"${pe[0]}\times10^{{{int(pe[1])}}}$"
    mr, sr = d["reproduced"]["mean_accuracy"]["mean"], d["reproduced"]["mean_accuracy"]["std"]
    mi, si = d["improved"]["mean_accuracy"]["mean"], d["improved"]["mean_accuracy"]["std"]
    lines.append(rf"{name} & ${mr:.2f}\pm{sr:.2f}$ & ${mi:.2f}\pm{si:.2f}$ & ${diff.mean():+.2f}$ & "
                 rf"$[{diff.mean()-h:.2f},\,{diff.mean()+h:.2f}]$ & ${tt:.2f}$ & {ps} & ${t['cohens_d']:.2f}$ \\")
open(os.path.join(HERE, "ttest_rows.tex"), "w", newline="\n").write("\n".join(lines).rstrip().removesuffix("\\\\").rstrip() + "\n")
print("\n".join(lines))
