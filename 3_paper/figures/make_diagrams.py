#!/usr/bin/env python3
"""
make_diagrams.py
================
Schematic figures for the RHG-CLIP paper.

fig_architecture.png : the RHG-CLIP pipeline, drawn to match the actual forward
                       pass in models/achg_clip.py (pre-pass -> MetaNet -> joint
                       graph -> GIN -> {ACGA, R-HGN-EC} -> feedback -> 2nd pass).
                       Novel blocks are marked.
fig_geometry.png     : why the Riemannian step matters - the Euclidean symplectic
                       update leaves the sphere, the retraction stays on it.
                       The drift arc is computed, not drawn by eye.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))

C_OURS = "#2a78d6"
C_PAPER = "#eb6834"
INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"
FROZEN = "#eef2f7"
FROZEN_E = "#9fb3cc"
BASE_FILL = "#f4f3f0"
BASE_EDGE = "#b8b6af"
NEW_FILL = "#e3eefb"
NEW_EDGE = C_OURS

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 6.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def box(ax, x, y, w, h, text, fill, edge, fontsize=6.4, weight="normal", ls="solid", tc=INK):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                       facecolor=fill, edgecolor=edge, linewidth=0.7, linestyle=ls, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=tc, zorder=4, fontweight=weight, linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, p0, p1, color=INK2, lw=0.7, style="-|>", ls="solid", rad=0.0, z=2):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=6.5,
                        color=color, linewidth=lw, linestyle=ls, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1.2, shrinkB=1.2)
    ax.add_patch(a)


# ---------------------------------------------------------------- architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 2.72))
    # small negative margin so the leftmost box borders are not clipped by bbox_inches
    ax.set_xlim(-0.016, 1.004); ax.set_ylim(-0.01, 1.0); ax.axis("off")

    YT, YB, YM = 0.735, 0.325, 0.530          # top / bottom / middle rails

    # ---- inputs
    box(ax, 0.006, 0.682, 0.064, 0.108, "image\n$x$", "#ffffff", BASE_EDGE)
    box(ax, 0.006, 0.272, 0.064, 0.108, 'class text\n"a photo of\na $\\{c\\}$"', "#ffffff", BASE_EDGE, fontsize=5.4)

    # ---- frozen CLIP
    box(ax, 0.086, 0.658, 0.098, 0.156, "CLIP vision\nencoder\n(frozen)", FROZEN, FROZEN_E, fontsize=6.0)
    box(ax, 0.086, 0.248, 0.098, 0.156, "CLIP text\nencoder\n(frozen)", FROZEN, FROZEN_E, fontsize=6.0)
    arrow(ax, (0.070, YT), (0.086, YT))
    arrow(ax, (0.070, YB), (0.086, YB))

    # ---- MetaNet
    box(ax, 0.212, 0.450, 0.090, 0.160, "MetaNet\nconditioned\nprompts $G,G_V$", BASE_FILL, BASE_EDGE, fontsize=5.8)
    arrow(ax, (0.184, YT), (0.232, YT)); arrow(ax, (0.232, YT), (0.232, 0.610))
    arrow(ax, (0.184, YB), (0.232, YB)); arrow(ax, (0.232, YB), (0.232, 0.450))
    ax.text(0.190, 0.762, r"$h^0_V$", fontsize=5.6, color=INK2, ha="left")
    ax.text(0.190, 0.282, r"$h^0_T$", fontsize=5.6, color=INK2, ha="left")

    # ---- graph build
    box(ax, 0.318, 0.450, 0.096, 0.160, "graph build\n$X$: MLP bridge\n$A$: $\\cos>0.8$", BASE_FILL, BASE_EDGE, fontsize=5.8)
    arrow(ax, (0.302, YM), (0.318, YM))

    # ---- GIN
    box(ax, 0.430, 0.450, 0.070, 0.160, "GIN\n4 layers\n16 hidden", BASE_FILL, BASE_EDGE, fontsize=5.8)
    arrow(ax, (0.414, YM), (0.430, YM))

    # ---- the two graph heads
    box(ax, 0.528, 0.664, 0.152, 0.146,
        "ACGA\nGIN enc. / inner-prod. dec.\n+ discriminator", BASE_FILL, BASE_EDGE, fontsize=5.3)
    box(ax, 0.528, 0.274, 0.152, 0.158,
        "R-HGN-EC   (ours)\ntangent proj. $\\rightarrow$ geodesic\nretraction $\\rightarrow$ $p \\perp q$",
        NEW_FILL, NEW_EDGE, fontsize=5.3)
    arrow(ax, (0.500, YM), (0.514, YM))
    ax.plot([0.514, 0.514], [0.353, 0.737], color=INK2, lw=0.7, zorder=2)
    arrow(ax, (0.514, 0.737), (0.528, 0.737))
    arrow(ax, (0.514, 0.353), (0.528, 0.353))

    # ---- losses out of the heads
    box(ax, 0.696, 0.686, 0.072, 0.102, r"$\mathcal{L}_{\rm recon}$" "\n" r"$+\,\mathcal{L}_{\rm adv}$", BASE_FILL, BASE_EDGE, fontsize=5.6)
    box(ax, 0.696, 0.302, 0.072, 0.102, r"$\mathcal{L}_{\rm energy}$", BASE_FILL, BASE_EDGE, fontsize=5.6)
    arrow(ax, (0.680, 0.737), (0.696, 0.737))
    arrow(ax, (0.680, 0.353), (0.696, 0.353))

    # ---- feedback into both encoders (second CLIP pass)
    box(ax, 0.528, 0.098, 0.152, 0.092, r"restore $q_{\rm final}\rightarrow(L,1,d)$", BASE_FILL, BASE_EDGE, fontsize=5.6)
    arrow(ax, (0.604, 0.274), (0.604, 0.190))
    ax.plot([0.528, 0.136], [0.144, 0.144], color=C_OURS, lw=0.85, zorder=2)
    ax.plot([0.136, 0.136], [0.144, 0.248], color=C_OURS, lw=0.85, zorder=2)
    arrow(ax, (0.136, 0.210), (0.136, 0.248), color=C_OURS, lw=0.85)
    ax.plot([0.136, 0.062], [0.144, 0.144], color=C_OURS, lw=0.85, zorder=2)
    ax.plot([0.062, 0.062], [0.144, 0.658], color=C_OURS, lw=0.85, zorder=2)
    arrow(ax, (0.062, 0.620), (0.062, 0.658), color=C_OURS, lw=0.85)
    ax.text(0.330, 0.160, "prompt feedback  —  second CLIP pass", fontsize=5.5, color=C_OURS, ha="center")

    # ---- objective head
    box(ax, 0.786, 0.556, 0.208, 0.150,
        "HAM-CR   (ours)\n$s\\,(\\cos\\theta_y-m)$, label smoothing $\\epsilon$\nsafe fp32 norm $\\epsilon_n=10^{-5}$",
        NEW_FILL, NEW_EDGE, fontsize=5.3)
    box(ax, 0.786, 0.318, 0.208, 0.150,
        "reference-anchored KD   (ours)\n$\\|q_{\\rm cur}-q_{\\rm frozen}\\|^2_2$\n$+\\,1-\\cos(h_T,h_T^{\\rm base})$",
        NEW_FILL, NEW_EDGE, fontsize=5.3)
    arrow(ax, (0.768, 0.631), (0.786, 0.631))
    arrow(ax, (0.768, 0.393), (0.786, 0.393))

    box(ax, 0.786, 0.086, 0.208, 0.118,
        r"$\mathcal{L}_{\rm total}=\mathcal{L}_{\rm HAM}+\lambda_1\mathcal{L}_{\rm recon}$" "\n"
        r"$+\,\lambda_2\mathcal{L}_{\rm adv}+\lambda_3\mathcal{L}_{\rm energy}+\lambda_{\rm KD}\mathcal{L}_{\rm KD}$",
        BASE_FILL, BASE_EDGE, fontsize=5.3)
    arrow(ax, (0.890, 0.318), (0.890, 0.204))

    # ---- legend
    ax.add_patch(FancyBboxPatch((0.006, 0.016), 0.018, 0.034,
                                boxstyle="round,pad=0.004,rounding_size=0.008",
                                facecolor=NEW_FILL, edgecolor=NEW_EDGE, linewidth=0.7))
    ax.text(0.030, 0.033, "contributed by this work", fontsize=5.6, color=INK2, va="center")
    ax.add_patch(FancyBboxPatch((0.196, 0.016), 0.018, 0.034,
                                boxstyle="round,pad=0.004,rounding_size=0.008",
                                facecolor=FROZEN, edgecolor=FROZEN_E, linewidth=0.7))
    ax.text(0.220, 0.033, "frozen CLIP backbone", fontsize=5.6, color=INK2, va="center")

    out = os.path.join(HERE, "fig_architecture.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}")


# ---------------------------------------------------------------- geometry
def fig_geometry():
    """(a,b) schematic of the two update rules; (c) MEASURED norm drift, obtained by
    importing the project's real integrator and running it - not an illustration."""
    import sys
    sys.path.insert(0, "/home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working/new_experiments/exp1H_v5_unified")
    import torch
    from models.hgn_ec.integrator import (symplectic_euler_step,
                                          riemannian_symplectic_euler_step)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.95),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

    th = np.pi / 4
    q = np.array([np.cos(th), np.sin(th)])
    tang = np.array([-np.sin(th), np.cos(th)])
    qdot = 0.9 * tang + 0.5 * q          # a velocity with a radial component
    dt = 1.0          # schematic step, chosen so the retraction stays legible

    for ax, mode in zip(axes[:2], ("euclidean", "riemannian")):
        ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Circle((0, 0), 1.0, facecolor="none", edgecolor=INK3,
                            linewidth=0.8, linestyle=(0, (3, 2)), zorder=1))
        ax.set_xlim(-1.30, 1.62); ax.set_ylim(-1.26, 2.02)

        if mode == "euclidean":
            q_new = q + dt * qdot
            col, title = C_PAPER, "(a) Euclidean symplectic step"
            note = r"$\|q_{t+1}\|\neq\|q_t\|$ : leaves $\mathbb{S}^{d-1}$"
            ax.annotate("", xy=q_new, xytext=q,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2,
                                        mutation_scale=6.5, shrinkA=0, shrinkB=0))
            ax.annotate("", xy=q_new, xytext=q_new / np.linalg.norm(q_new),
                        arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6,
                                        mutation_scale=4.5, shrinkA=0, shrinkB=0))
            ax.text(q_new[0] + 0.10, q_new[1] + 0.02,
                    f"norm drift\n{np.linalg.norm(q_new) - 1:+.2f}",
                    fontsize=5.4, color=INK2, ha="left", va="center")
            ax.text(q_new[0] - 0.14, q_new[1] + 0.12, r"$q_{t+1}$",
                    fontsize=6.4, color=col, ha="right")
        else:
            v = qdot - np.dot(q, qdot) * q
            q_un = q + dt * v
            q_new = q_un / np.linalg.norm(q_un)
            col, title = C_OURS, "(b) Riemannian step (ours)"
            note = r"$\|q_{t+1}\|=\|q_t\|$ : stays on $\mathbb{S}^{d-1}$"
            ax.plot([q[0] - 0.46 * v[0], q[0] + 1.16 * v[0]],
                    [q[1] - 0.46 * v[1], q[1] + 1.16 * v[1]],
                    color=INK3, lw=0.55, zorder=2)
            ax.annotate("", xy=q_un, xytext=q,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2,
                                        mutation_scale=6.5, shrinkA=0, shrinkB=0))
            ax.annotate("", xy=q_new, xytext=q_un,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.95,
                                        linestyle=(0, (2.2, 1.6)), mutation_scale=6,
                                        shrinkA=0, shrinkB=0))
            ax.plot(*q_un, "o", ms=2.8, color=col, alpha=0.5, mec="none", zorder=4)
            ax.text(q_un[0] - 0.12, q_un[1] + 0.13, r"$q_t+\Delta t\,v_t$",
                    fontsize=5.6, color=INK2, ha="right")
            ax.text((q_un[0] + q_new[0]) / 2 + 0.13, (q_un[1] + q_new[1]) / 2,
                    r"$\Pi_{\mathbb{S}}$", fontsize=6.4, color=col, ha="left", va="center")
            ax.text(q[0] - 0.44 * v[0] + 0.03, q[1] - 0.44 * v[1] - 0.05,
                    r"$\mathcal{T}_{q_t}\mathbb{S}^{d-1}$", fontsize=5.5,
                    color=INK2, ha="left", va="top")
            ax.text(q_new[0] - 0.13, q_new[1] - 0.07, r"$q_{t+1}$",
                    fontsize=6.4, color=col, ha="right")

        ax.plot(*q, "o", ms=3.8, color=INK, mec="white", mew=0.5, zorder=5)
        ax.plot(*q_new, "o", ms=3.8, color=col, mec="white", mew=0.5, zorder=5)
        ax.text(q[0] + 0.10, q[1] - 0.14, r"$q_t$", fontsize=6.4, color=INK, ha="left")
        ax.set_title(title, fontsize=6.6, color=INK, pad=2)
        ax.text(0.5, 0.012, note, transform=ax.transAxes, fontsize=5.8,
                color=INK2, ha="center")

    # ---- (c) measured drift, running the project's own integrator
    torch.manual_seed(0)
    B, D, STEPS = 8, 64, 200
    q0 = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    p0 = torch.randn(B, D) * 0.1
    traces = {}
    for name, step in (("Euclidean (published)", symplectic_euler_step),
                       ("Riemannian (ours)", riemannian_symplectic_euler_step)):
        torch.manual_seed(1)                      # identical velocity sequence for both
        qq, pp = q0.clone(), p0.clone()
        norms = [qq.norm(dim=-1).mean().item()]
        for _ in range(STEPS):
            qd = torch.randn_like(qq) * 0.1
            pd = torch.randn_like(pp) * 0.1
            qq, pp = step(qq, pp, qd, pd, 0.1)
            norms.append(qq.norm(dim=-1).mean().item())
        traces[name] = norms

    ax = axes[2]
    for name, col in (("Euclidean (published)", C_PAPER), ("Riemannian (ours)", C_OURS)):
        ax.plot(traces[name], color=col, lw=1.4, label=name)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e3e2de", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK3); ax.spines[side].set_linewidth(0.6)
    ax.set_xlabel("integration step", fontsize=6.6, color=INK)
    ax.set_ylabel(r"mean $\|q\|_2$", fontsize=6.6, color=INK)
    ax.tick_params(labelsize=6.0, colors=INK2, width=0.6, length=2.4)
    ax.set_title("(c) measured norm drift, 200 steps", fontsize=6.6, color=INK, pad=2)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.5,
              labelcolor=INK2, borderpad=0.1)
    final_e = traces["Euclidean (published)"][-1]
    final_r = traces["Riemannian (ours)"][-1]
    ax.text(STEPS, final_e, f"  {final_e:.3f}", fontsize=5.6, color=C_PAPER,
            va="center", ha="left")
    ax.text(STEPS, final_r, f"  {final_r:.3f}", fontsize=5.6, color=C_OURS,
            va="center", ha="left")
    ax.set_xlim(0, STEPS * 1.16)

    fig.subplots_adjust(wspace=0.18)
    out = os.path.join(HERE, "fig_geometry.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}  (euclid {final_e:.4f} vs riemann {final_r:.4f})")


if __name__ == "__main__":
    fig_architecture()
    fig_geometry()


# ---------------------------------------------------------------- deck variant
def fig_architecture_deck():
    """A simplified architecture diagram for the slide deck.

    The paper figure packs 5.3pt labels into a 7.16in canvas; scaled onto a
    128mm slide that text projects at roughly 3.7pt, which is unreadable from a
    seat. This version keeps the same pipeline but with fewer boxes and type
    large enough to read at projection size.
    """
    fig, ax = plt.subplots(figsize=(5.0, 2.45))
    ax.set_xlim(-0.015, 1.005); ax.set_ylim(-0.01, 1.0); ax.axis("off")
    FS = 8.2

    # row 1 - frozen backbone + prompts
    box(ax, 0.010, 0.660, 0.150, 0.230, "image  +\nclass text", "#ffffff", BASE_EDGE, fontsize=FS)
    box(ax, 0.192, 0.660, 0.185, 0.230, "frozen CLIP\nencoders", FROZEN, FROZEN_E, fontsize=FS)
    box(ax, 0.409, 0.660, 0.185, 0.230, "learnable\nprompts", BASE_FILL, BASE_EDGE, fontsize=FS)
    box(ax, 0.626, 0.660, 0.175, 0.230, "prompt graph\n+ GIN", BASE_FILL, BASE_EDGE, fontsize=FS)
    arrow(ax, (0.160, 0.775), (0.192, 0.775), lw=0.9)
    arrow(ax, (0.377, 0.775), (0.409, 0.775), lw=0.9)
    arrow(ax, (0.594, 0.775), (0.626, 0.775), lw=0.9)

    # row 2 - the two graph heads
    box(ax, 0.470, 0.355, 0.175, 0.200, "ACGA", BASE_FILL, BASE_EDGE, fontsize=FS)
    box(ax, 0.700, 0.330, 0.290, 0.225,
        "R-HGN-EC   (ours)\ntangent proj. + geodesic\nretraction, $\\|q\\|$ preserved",
        NEW_FILL, NEW_EDGE, fontsize=7.0)
    arrow(ax, (0.713, 0.660), (0.713, 0.600), lw=0.9)
    ax.plot([0.558, 0.845], [0.600, 0.600], color=INK2, lw=0.9, zorder=2)
    arrow(ax, (0.558, 0.600), (0.558, 0.555), lw=0.9)
    arrow(ax, (0.845, 0.600), (0.845, 0.555), lw=0.9)

    # row 3 - objective
    box(ax, 0.470, 0.045, 0.250, 0.215,
        "HAM-CR   (ours)\n$s(\\cos\\theta_y - m)$", NEW_FILL, NEW_EDGE, fontsize=7.4)
    box(ax, 0.745, 0.045, 0.245, 0.215,
        "anchored KD   (ours)\nno exemplars", NEW_FILL, NEW_EDGE, fontsize=7.4)
    arrow(ax, (0.845, 0.330), (0.845, 0.260), lw=0.9)
    arrow(ax, (0.595, 0.355), (0.595, 0.260), lw=0.9)

    # Feedback loop back into the frozen encoders, routed BELOW the objective
    # boxes so the line never crosses them.
    ax.plot([0.860, 0.860], [0.045, 0.014], color=C_OURS, lw=1.1, zorder=2)
    ax.plot([0.860, 0.176], [0.014, 0.014], color=C_OURS, lw=1.1, zorder=2)
    ax.plot([0.176, 0.176], [0.014, 0.600], color=C_OURS, lw=1.1, zorder=2)
    ax.plot([0.176, 0.285], [0.600, 0.600], color=C_OURS, lw=1.1, zorder=2)
    arrow(ax, (0.285, 0.600), (0.285, 0.660), color=C_OURS, lw=1.1)
    ax.text(0.300, 0.470, "prompt feedback", fontsize=7.0, color=C_OURS,
            ha="left", va="center")

    ax.add_patch(FancyBboxPatch((0.012, 0.055), 0.030, 0.055,
                                boxstyle="round,pad=0.004,rounding_size=0.008",
                                facecolor=NEW_FILL, edgecolor=NEW_EDGE, linewidth=0.8))
    ax.text(0.055, 0.082, "ours", fontsize=7.4, color=INK2, va="center")

    out = os.path.join(HERE, "fig_architecture_deck.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}")


if True:
    fig_architecture_deck()
