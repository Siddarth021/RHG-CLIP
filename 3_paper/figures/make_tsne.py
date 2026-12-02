#!/usr/bin/env python3
"""
make_tsne.py
============
Regenerates the t-SNE feature visualisation with ONE DISTINCT COLOUR PER CLASS,
matching the convention of Fig. 5 of the original paper ("samples from different
tasks use distinct shapes, and classes use unique colours").

The previously shipped plot shaded every base class from a single `Blues` ramp
and every novel class from a single `Oranges` ramp, so individual classes were
indistinguishable. Here each class gets its own hue; base vs. novel is carried
by marker shape as a second, redundant encoding, so class/session identity is
never conveyed by colour alone.

Features are extracted from the real session checkpoints of both models.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = "/home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working/ACHG-CLIP-REPRODUCED-FINAL"
IMPROVED = "/home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working/new_experiments/exp1H_v5_unified"

INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8984"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 6.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def build_model(root: str, device):
    """Instantiate the model exactly as that repo's runner does."""
    sys.path.insert(0, root)
    for mod in list(sys.modules):
        if mod.split(".")[0] in {"models", "data", "training", "evaluation",
                                 "losses", "utils", "run_cifar100"}:
            del sys.modules[mod]

    from models.achg_clip import ACHGCLIP, ACHGCLIPConfig
    from models.clip.clip_wrapper import CLIPConfig
    from run_cifar100 import SimplePatchifier, VOCAB_SIZE, MAX_TEXT_LEN

    d_model, d_e, d_k, heads, layers, ffn = 1024, 768, 64, 16, 24, 4096
    clip_cfg = CLIPConfig(variant="ViT-L/14", d_model=d_model, d_e=d_e, d_k=d_k,
                          num_heads=heads, num_layers=layers, vocab_size=VOCAB_SIZE,
                          max_text_len=MAX_TEXT_LEN, patch_dim=1, max_patches=1,
                          ffn_hidden_dim=ffn, dropout=0.0)
    kw = dict(clip=clip_cfg, num_layers=layers, prompt_dim=d_model,
              node_feature_dim=d_model, mlp_bridge_hidden_dim=128,
              gin_num_layers=4, gin_hidden_dim=16, acga_latent_dim=64,
              hgnec_compressed_dim=8, hgnec_restored_dim=16)
    try:
        cfg = ACHGCLIPConfig(**kw, hgnec_use_riemannian=True)
    except TypeError:
        cfg = ACHGCLIPConfig(**kw)          # reproduction has no such flag
    return ACHGCLIP(cfg).to(device), SimplePatchifier().to(device)


@torch.no_grad()
def extract(root, ckpt_path, dataset, seed, n_base, n_novel, per_class, device):
    model, patchifier = build_model(root, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"      loaded {os.path.basename(ckpt_path)} "
          f"(missing {len(missing)}, unexpected {len(unexpected)})")
    model.eval()

    from data.registry import get_data_manager
    cfg_name = "mini_imagenet.yaml" if dataset == "miniimagenet" else f"{dataset}.yaml"
    with open(os.path.join(root, "configs/data", cfg_name)) as fh:
        data_cfg = yaml.safe_load(fh)
    if isinstance(data_cfg.get("seed"), dict):
        data_cfg["seed"]["value"] = seed
    else:
        data_cfg["seed"] = seed

    mgr = get_data_manager(data_cfg, data_root=os.path.join(root, "datasets"),
                           synthetic=False, num_workers=2, eval_batch_size=32)
    base = list(mgr.class_ordering[:n_base])
    novel = list(mgr.class_ordering[mgr.base_classes:mgr.base_classes + n_novel])
    wanted = set(base + novel)

    loader = mgr.get_session(mgr.num_sessions - 1).test_loader
    feats, labels, count = [], [], {c: 0 for c in wanted}
    for images, targets in loader:
        images = images.to(device)
        out = model.vision_only_forward(patchifier(images), dt=0.01)
        h = F.normalize(out.h_vision.float(), dim=-1).cpu().numpy()
        for f, t in zip(h, targets.numpy()):
            c = int(t)
            if c in count and count[c] < per_class:
                feats.append(f); labels.append(c); count[c] += 1
        if all(count[c] >= per_class for c in wanted):
            break
    del model
    torch.cuda.empty_cache()
    return np.asarray(feats), np.asarray(labels), base, novel


def panel(ax, emb, labels, base, novel, title):
    # One distinct hue per class. Base and novel are drawn from two different
    # sweeps of the same cyclic map so that a class is identifiable on its own,
    # while marker shape redundantly encodes base vs. novel.
    cmap = matplotlib.colormaps.get_cmap("hsv")
    base_cols = {c: cmap(0.02 + 0.46 * i / max(len(base) - 1, 1)) for i, c in enumerate(base)}
    novel_cols = {c: cmap(0.54 + 0.44 * i / max(len(novel) - 1, 1)) for i, c in enumerate(novel)}

    for c in base:
        m = labels == c
        if m.any():
            ax.scatter(emb[m, 0], emb[m, 1], s=7, color=base_cols[c], marker="o",
                       alpha=0.80, linewidths=0, zorder=3)
    for c in novel:
        m = labels == c
        if m.any():
            ax.scatter(emb[m, 0], emb[m, 1], s=16, color=novel_cols[c], marker="^",
                       alpha=0.95, edgecolors="white", linewidths=0.35, zorder=4)

    ax.set_title(title, fontsize=7.0, color=INK, pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK3); s.set_linewidth(0.5)


DS_TITLE = {"cifar100": "CIFAR-100", "miniimagenet": "miniImageNet",
            "cub200": "CUB-200-2011"}
LAST_SESSION = {"cifar100": 8, "miniimagenet": 8, "cub200": 10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cifar100", "miniimagenet", "cub200"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_base", type=int, default=10)
    ap.add_argument("--n_novel", type=int, default=10)
    ap.add_argument("--per_class", type=int, default=40)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    runs = []
    for ds in args.datasets:
        ck = os.path.join(IMPROVED, "results_ttest", ds, f"seed_{args.seed}",
                          f"session_{LAST_SESSION[ds]}.pt")
        if not os.path.exists(ck):
            ck = os.path.join(IMPROVED, "results_ttest", ds,
                              f"seed_{args.seed}", "best_checkpoint.pt")
        if not os.path.exists(ck):
            print(f"[skip] no checkpoint for {ds}")
            continue
        print(f"[*] {DS_TITLE[ds]}")
        f, l, b, n = extract(IMPROVED, ck, ds, args.seed,
                             args.n_base, args.n_novel, args.per_class, device)
        print(f"      {f.shape[0]} samples / {len(set(l.tolist()))} classes")
        runs.append((DS_TITLE[ds], f, l, b, n))

    if not runs:
        print("[fail] nothing to plot")
        return 1

    fig, axes = plt.subplots(1, len(runs), figsize=(7.16, 2.45))
    if len(runs) == 1:
        axes = [axes]
    for ax, (name, f, l, b, n) in zip(axes, runs):
        emb = TSNE(n_components=2, perplexity=30, random_state=42,
                   init="pca", max_iter=1000).fit_transform(f)
        panel(ax, emb, l, b, n, name)

    handles = [
        Line2D([], [], marker="o", ls="none", ms=3.4, color=INK3,
               label="base classes"),
        Line2D([], [], marker="^", ls="none", ms=3.8, color=INK3,
               markeredgecolor="white", markeredgewidth=0.35,
               label="novel classes (5-shot)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=6.6, bbox_to_anchor=(0.5, -0.045), labelcolor=INK2,
               handletextpad=0.4, columnspacing=1.6)

    out = os.path.join(HERE, "fig_tsne.png")
    fig.subplots_adjust(wspace=0.06, bottom=0.08)
    fig.savefig(out)
    plt.close(fig)

    # Emit the benchmark list so the paper caption can never go stale when a
    # dataset is added or dropped from this figure.
    names = [r[0] for r in runs]
    phrase = names[0] if len(names) == 1 else \
        " and ".join([", ".join(names[:-1]), names[-1]])
    with open(os.path.join(HERE, "tsne_datasets.tex"), "w") as fh:
        fh.write("\\newcommand{\\tsnedatasets}{%s}%%\n" % phrase)

    print(f"[ok] {out}  ({phrase})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
