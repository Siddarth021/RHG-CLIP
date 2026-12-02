"""Compact two-architecture ablation table (reads ablation_table.tex, writes ablation_wide.tex)."""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
txt = open(os.path.join(HERE, "ablation_table.tex"), encoding="utf-8").read()
data, ds, model = {}, None, None
for line in txt.splitlines():
    m = re.search(r"multirow\{8\}\{\*\}\{([^}]*)\}", line)
    if m: ds = m.group(1)
    m = re.search(r"multirow\{4\}\{\*\}\{(reproduction|RHG-CLIP)\}", line)
    if m: model = m.group(1)
    m = re.search(r"(\\ding\{55\}|\\checkmark)\s*&\s*(\\ding\{55\}|\\checkmark)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*\\\\", line)
    if m and ds and model:
        data.setdefault(ds, {}).setdefault(model, []).append((m.group(1), m.group(2), m.group(3), m.group(4)))
out = [r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{lccrrrr}", r"\toprule",
       r" & & & \multicolumn{2}{c}{ACHG-CLIP (reproduction)} & \multicolumn{2}{c}{RHG-CLIP} \\",
       r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
       r"Dataset & HGN-EC & ACGA & $\bar{A}\uparrow$ & $\Delta\mathrm{PD}\downarrow$ & $\bar{A}\uparrow$ & $\Delta\mathrm{PD}\downarrow$ \\",
       r"\midrule"]
for i, (ds, md) in enumerate(data.items()):
    for j in range(4):
        a, b, am, dm = md["reproduction"][j]
        _, _, ar, dr = md["RHG-CLIP"][j]
        name = rf"\multirow{{4}}{{*}}{{{ds}}}" if j == 0 else ""
        out.append(rf"{name} & {a} & {b} & {am} & {dm} & {ar} & {dr} \\")
    out.append(r"\midrule" if i < len(data) - 1 else r"\bottomrule")
out.append(r"\end{tabular}")
open(os.path.join(HERE, "ablation_wide.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
