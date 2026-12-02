#!/usr/bin/env python3
"""
generate_class_cluster_plots.py
================================
Generates publication-quality 2D t-SNE feature cluster visualizations
corresponding to Fig. 5 in the paper:
"t-SNE Visualization. It projects high-dimensional features into a 2D space,
where different colors distinguish old classes and novel classes."

Compares:
1. ACHG-CLIP Reproduced baseline
2. RHG-CLIP Improved model
Demonstrating intra-class compactness and inter-class separability.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from data.registry import get_data_manager
from models.achg_clip import ACHGCLIP, ACHGCLIPConfig
from models.clip.clip_wrapper import CLIPConfig
from run_cifar100 import SimplePatchifier, VOCAB_SIZE, MAX_TEXT_LEN


def extract_session_features(model, patchifier, loader, target_classes, device, max_samples_per_class=30):
    model.eval()
    feats_list = []
    labels_list = []
    counts = {c: 0 for c in target_classes}

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            patches = patchifier(images)
            out = model.vision_only_forward(patches, dt=0.01) if hasattr(model, 'vision_only_forward') else model(patches, None, dt=0.01)
            h_v = F.normalize(out.h_vision.float(), dim=-1).cpu().numpy()

            for feat, label in zip(h_v, targets.numpy()):
                c = int(label)
                if c in counts and counts[c] < max_samples_per_class:
                    feats_list.append(feat)
                    labels_list.append(c)
                    counts[c] += 1

            if all(counts[c] >= max_samples_per_class for c in target_classes):
                break

    return np.array(feats_list), np.array(labels_list)


def plot_tsne_clusters(features, labels, base_classes, novel_classes, output_path, title="t-SNE Class Cluster Projection"):
    print(f"Running t-SNE on {features.shape[0]} samples across {len(set(labels))} classes...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    embedding = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8), dpi=300)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Color palette
    try:
        base_cmap = matplotlib.colormaps.get_cmap("Blues")
        novel_cmap = matplotlib.colormaps.get_cmap("Oranges")
    except AttributeError:
        base_cmap = plt.get_cmap("Blues")
        novel_cmap = plt.get_cmap("Oranges")

    # Plot base classes
    for idx, c in enumerate(base_classes):
        mask = (labels == c)
        if np.any(mask):
            c_val = 0.3 + 0.6 * (idx / max(len(base_classes), 1))
            plt.scatter(
                embedding[mask, 0], embedding[mask, 1],
                color=base_cmap(c_val),
                marker='o', s=35, alpha=0.6,
                label="Base Classes (Old)" if idx == 0 else None,
                edgecolors='none'
            )

    # Plot novel classes
    for idx, c in enumerate(novel_classes):
        mask = (labels == c)
        if np.any(mask):
            c_val = 0.4 + 0.5 * (idx / max(len(novel_classes), 1))
            plt.scatter(
                embedding[mask, 0], embedding[mask, 1],
                color=novel_cmap(c_val),
                marker='^', s=45, alpha=0.85,
                label="Novel Classes (Few-Shot)" if idx == 0 else None,
                edgecolors='black', linewidths=0.5
            )

    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.legend(loc="upper right", frameon=True, fontsize=11)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[+] Successfully saved t-SNE plot to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate FSCIL class cluster t-SNE plots (Paper Fig. 5)")
    parser.add_argument("--dataset", type=str, default="cifar100", choices=["cifar100", "miniimagenet", "cub200"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--output_path", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Determine paths
    if not args.checkpoint:
        args.checkpoint = os.path.join(SCRIPT_DIR, f"results_ttest/{args.dataset}/seed_{args.seed}/session_8.pt")
        if not os.path.exists(args.checkpoint):
            args.checkpoint = os.path.join(SCRIPT_DIR, f"results_ttest/{args.dataset}/seed_{args.seed}/best_checkpoint.pt")

    if not args.output_path:
        args.output_path = os.path.join(SCRIPT_DIR, f"results_ttest/plots/tsne_clusters_{args.dataset}_seed_{args.seed}.png")

    if not os.path.exists(args.checkpoint):
        print(f"[ERROR] Checkpoint not found at: {args.checkpoint}")
        return

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Load data manager
    cfg_name = "mini_imagenet.yaml" if args.dataset == "miniimagenet" else f"{args.dataset}.yaml"
    cfg_file = os.path.join(SCRIPT_DIR, f"configs/data/{cfg_name}")
    with open(cfg_file) as f:
        data_cfg = yaml.safe_load(f)

    if isinstance(data_cfg.get("seed"), dict):
        data_cfg["seed"]["value"] = args.seed
    else:
        data_cfg["seed"] = args.seed

    manager = get_data_manager(data_cfg, data_root="./datasets", synthetic=False, num_workers=4, eval_batch_size=64)

    # Build model
    variant = "ViT-L/14"
    d_model, d_e, d_k, num_heads, num_layers, ffn_hidden_dim = 1024, 768, 64, 16, 24, 4096
    clip_cfg = CLIPConfig(variant=variant, d_model=d_model, d_e=d_e, d_k=d_k, num_heads=num_heads, num_layers=num_layers, vocab_size=VOCAB_SIZE, max_text_len=MAX_TEXT_LEN, patch_dim=1, max_patches=1, ffn_hidden_dim=ffn_hidden_dim, dropout=0.0)
    achg_cfg = ACHGCLIPConfig(clip=clip_cfg, num_layers=num_layers, prompt_dim=d_model, node_feature_dim=d_model, mlp_bridge_hidden_dim=128, gin_num_layers=4, gin_hidden_dim=16, acga_latent_dim=64, hgnec_compressed_dim=8, hgnec_restored_dim=16, hgnec_use_riemannian=True)

    model = ACHGCLIP(achg_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    patchifier = SimplePatchifier().to(device)

    # Select representative classes for visualization (e.g. 10 base classes and 10 novel classes)
    base_classes = manager.class_ordering[:10]
    novel_classes = manager.class_ordering[manager.base_classes:manager.base_classes + 10]
    selected_classes = base_classes + novel_classes

    # Load test loader
    session_last = manager.get_session(manager.num_sessions - 1)
    features, labels = extract_session_features(model, patchifier, session_last.test_loader, selected_classes, device, max_samples_per_class=40)

    title = f"RHG-CLIP Feature Cluster Visualization (Fig. 5, {args.dataset.upper()} Seed {args.seed})"
    plot_tsne_clusters(features, labels, base_classes, novel_classes, args.output_path, title=title)


if __name__ == "__main__":
    main()
