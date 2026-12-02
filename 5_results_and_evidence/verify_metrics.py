#!/usr/bin/env python3
"""
Recompute every reported statistic directly from the per-seed eval_summary.json
files, so that nothing in the paper/deck is copied from a prose document.

Emits: VERIFIED_METRICS.json + a human-readable report.
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st

import numpy as np
from scipy import stats as sps

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
IMPROVED = os.path.join(ROOT_DIR, "2_improved_RHG-CLIP")
REPRO = os.path.join(ROOT_DIR, "1_reproduced_ACHG-CLIP")
SEEDS = [42, 100, 2023, 2024, 777, 888, 999, 1234, 4321, 5555]
DATASETS = ["cifar100", "miniimagenet", "cub200"]

# Published targets, transcribed from Ma et al., IEEE TIP 2026 (Tables I-III).
PAPER = {
    "cifar100": {
        "ours": [88.02, 85.89, 84.69, 81.81, 81.23, 81.02, 80.34, 79.38, 78.30],
        "cpe_clip": [87.75, 84.57, 83.65, 81.56, 81.19, 80.86, 79.74, 78.89, 77.80],
    },
    "miniimagenet": {
        "ours": [90.28, 88.77, 86.13, 85.05, 85.32, 83.25, 82.50, 82.33, 81.86],
        "cpe_clip": [89.62, 88.12, 86.16, 85.57, 85.26, 83.70, 82.32, 81.74, 81.16],
    },
    "cub200": {
        "ours": [80.80, 76.58, 75.13, 70.14, 70.03, 68.96, 66.80, 66.22, 64.46, 62.70, 63.13],
        "cpe_clip": [80.56, 76.61, 74.40, 70.47, 69.83, 68.89, 65.84, 65.44, 63.45, 62.61, 62.84],
    },
}


def normalize(summary: dict):
    if "session_accuracies" in summary:
        accs = list(summary["session_accuracies"])
    elif "Accuracy after every incremental session" in summary:
        d = summary["Accuracy after every incremental session"]
        accs = [d[str(k)] if str(k) in d else d[k] for k in range(len(d))]
    else:
        raise ValueError(f"unknown schema: {list(summary)}")
    accs = [float(a) * 100.0 if float(a) <= 1.0 else float(a) for a in accs]
    return accs


def collect(root: str, dataset: str):
    """Return {seed: sessions[]} for every seed that has a summary."""
    out = {}
    for seed in SEEDS:
        p = os.path.join(root, "results_ttest", dataset, f"seed_{seed}", "eval_summary.json")
        if os.path.exists(p):
            with open(p) as fh:
                out[seed] = normalize(json.load(fh))
    return out


def describe(vals):
    vals = [float(v) for v in vals]
    n = len(vals)
    mean = sum(vals) / n
    sd = st.stdev(vals) if n > 1 else 0.0
    sem = sd / (n ** 0.5) if n > 1 else 0.0
    # two-sided 95% CI on the mean using the t distribution
    if n > 1:
        tcrit = sps.t.ppf(0.975, n - 1)
        ci = (mean - tcrit * sem, mean + tcrit * sem)
    else:
        ci = (mean, mean)
    return {"n": n, "mean": round(mean, 2), "std": round(sd, 2), "sem": round(sem, 4),
            "ci95": [round(ci[0], 2), round(ci[1], 2)],
            "min": round(min(vals), 2), "max": round(max(vals), 2)}


def main():
    report = {"seeds": SEEDS, "datasets": {}}
    lines = []

    for ds in DATASETS:
        imp = collect(IMPROVED, ds)
        rep = collect(REPRO, ds)
        paper_ours = PAPER[ds]["ours"]
        nsess = len(paper_ours)

        entry = {"num_sessions": nsess,
                 "paper_ours": paper_ours,
                 "paper_cpe_clip": PAPER[ds]["cpe_clip"],
                 "paper_ours_mean": round(sum(paper_ours) / nsess, 2),
                 "paper_ours_pd": round(paper_ours[0] - paper_ours[-1], 2)}

        for name, data in (("improved", imp), ("reproduced", rep)):
            if not data:
                entry[name] = None
                continue
            seeds_present = sorted(data, key=SEEDS.index)
            # sanity: every seed must have the same number of sessions as the paper
            bad = {s: len(v) for s, v in data.items() if len(v) != nsess}
            per_seed = {}
            for s in seeds_present:
                a = data[s]
                per_seed[s] = {"sessions": [round(x, 2) for x in a],
                               "mean": round(sum(a) / len(a), 2),
                               "pd": round(a[0] - a[-1], 2)}
            means = [per_seed[s]["mean"] for s in seeds_present]
            pds = [per_seed[s]["pd"] for s in seeds_present]
            sess_mat = np.array([data[s] for s in seeds_present], dtype=float)

            entry[name] = {
                "seeds_present": seeds_present,
                "session_count_mismatches": bad,
                "per_seed": per_seed,
                "session_mean": [round(x, 2) for x in sess_mat.mean(axis=0)],
                "session_std": [round(x, 2) for x in sess_mat.std(axis=0, ddof=1)],
                "mean_accuracy": describe(means),
                "performance_drop": describe(pds),
                "base_accuracy": describe(sess_mat[:, 0]),
                "final_accuracy": describe(sess_mat[:, -1]),
            }

        # ---- statistical tests (improved vs reproduced, matched seeds) ----
        tests = {}
        if imp and rep:
            common = [s for s in SEEDS if s in imp and s in rep]
            a = np.array([sum(imp[s]) / len(imp[s]) for s in common])
            b = np.array([sum(rep[s]) / len(rep[s]) for s in common])
            t, p = sps.ttest_rel(a, b)
            diff = a - b
            # Cohen's d for paired samples
            d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else float("inf")
            tests["paired_improved_vs_reproduced"] = {
                "n_matched": len(common), "seeds": common,
                "t": round(float(t), 4), "p": float(p), "df": len(common) - 1,
                "mean_gain": round(float(diff.mean()), 2),
                "cohens_d": round(float(d), 2),
                "significant_at_0.05": bool(p < 0.05),
            }
        # one-sample vs the single published scalar
        for name, data in (("improved", imp), ("reproduced", rep)):
            if not data:
                continue
            seeds_present = sorted(data, key=SEEDS.index)
            means = np.array([sum(data[s]) / len(data[s]) for s in seeds_present])
            target = entry["paper_ours_mean"]
            t, p = sps.ttest_1samp(means, target)
            tests[f"one_sample_{name}_vs_paper"] = {
                "n": len(means), "paper_target": target,
                "t": round(float(t), 4), "p": float(p), "df": len(means) - 1,
                "mean_difference": round(float(means.mean() - target), 2),
                "significant_at_0.05": bool(p < 0.05),
            }
        entry["tests"] = tests
        report["datasets"][ds] = entry

        # ---- text report ----
        lines.append(f"\n{'='*100}\n{ds.upper()}  ({nsess} sessions)\n{'='*100}")
        lines.append(f"paper ACHG-CLIP   mean={entry['paper_ours_mean']:.2f}  PD={entry['paper_ours_pd']:.2f}")
        for name in ("reproduced", "improved"):
            e = entry.get(name)
            if not e:
                lines.append(f"{name:12s} MISSING")
                continue
            ma, pd_ = e["mean_accuracy"], e["performance_drop"]
            lines.append(
                f"{name:12s} n={ma['n']:2d}  mean={ma['mean']:.2f} +/- {ma['std']:.2f} "
                f"CI95=[{ma['ci95'][0]:.2f},{ma['ci95'][1]:.2f}]  "
                f"PD={pd_['mean']:.2f} +/- {pd_['std']:.2f}  "
                f"A0={e['base_accuracy']['mean']:.2f}  Alast={e['final_accuracy']['mean']:.2f}")
            if e["session_count_mismatches"]:
                lines.append(f"             !! session-count mismatch: {e['session_count_mismatches']}")
        for k, v in tests.items():
            lines.append(f"  {k}: t={v['t']}  p={v['p']:.3e}  df={v['df']}  "
                         + (f"gain={v['mean_gain']}  d={v['cohens_d']}" if "mean_gain" in v
                            else f"diff={v['mean_difference']}"))

    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERIFIED_METRICS.json")
    with open(out_json, "w") as fh:
        json.dump(report, fh, indent=2)

    txt = "\n".join(lines)
    print(txt)
    with open(out_json.replace(".json", ".txt"), "w") as fh:
        fh.write(txt + "\n")
    print(f"\n[written] {out_json}")


if __name__ == "__main__":
    main()
