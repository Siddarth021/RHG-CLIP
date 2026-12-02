#!/usr/bin/env python3
"""
train_achg_official.py
======================
Full Benchmark Trainer for ACHG-CLIP Reproduction (Ma et al., IEEE TIP 2026).
Supports: CIFAR-100, miniImageNet, CUB-200.
Strictly adheres to published paper specifications:
- ViT-B/16 backbone
- 4-layer GIN (hidden dim 16)
- ACGA (latent dim 64)
- HGN-EC (Symplectic Euler dt=0.01)
- Lion optimizer (lr=0.000325, weight_decay=1e-3)
- Loss: L_total = L_CE + 0.04 * L_ACGA + 0.04 * L_energy
- All results saved directly to disk in results/<run_name>/eval_summary.json
"""

import os
import sys
import gc
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
from lion_pytorch import Lion

# Add repo paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)
CPE_REPO = os.path.join(SCRIPT_DIR, "../important/cpe_clip_repo")
sys.path.append(CPE_REPO)

from models.achg_clip_official import ACHGCLIPOfficial
from CoLeLib.datasets import CIFAR100FSCIL, MiniImageNetFSCIL, CUB200FSCIL


def parse_args():
    parser = argparse.ArgumentParser(description="Train ACHG-CLIP Official Model")
    parser.add_argument("--dataset", type=str, required=True, choices=["cifar100", "miniimagenet", "cub200"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimizer", type=str, default="lion", choices=["lion", "sgd"])
    parser.add_argument("--lr", type=float, default=0.000325)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--base_epochs", type=int, default=None)
    parser.add_argument("--incremental_epochs", type=int, default=5)
    parser.add_argument("--base_batch_size", type=int, default=None)
    parser.add_argument("--incremental_batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--grad_accum", type=int, default=3)
    parser.add_argument("--grad_clip", type=float, default=4.0)
    parser.add_argument("--acga_weight", type=float, default=0.04)
    parser.add_argument("--energy_weight", type=float, default=0.04)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def evaluate(model, eval_loaders, text_tokens, attn_mask, device):
    """
    Evaluates model across all seen experiences in eval_loaders.
    Returns overall top-1 accuracy percentage.
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for loader in eval_loaders:
            for images, targets in loader:
                images = images.to(device)
                targets = targets.long().to(device)
                logits, _, _ = model(images, text_tokens, attn_mask)
                preds = logits.argmax(dim=-1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def main():
    args = parse_args()
    set_seed(args.seed)

    # Defaults per dataset
    default_configs = {
        "cifar100": {"base_epochs": 5, "base_batch_size": 32, "splits_root": os.path.join(CPE_REPO, "splits/cifar100")},
        "miniimagenet": {"base_epochs": 5, "base_batch_size": 32, "splits_root": os.path.join(CPE_REPO, "splits/miniimagenet")},
        "cub200": {"base_epochs": 6, "base_batch_size": 4, "splits_root": os.path.join(CPE_REPO, "splits/cub200")}
    }

    cfg = default_configs[args.dataset]
    base_epochs = args.base_epochs if args.base_epochs is not None else cfg["base_epochs"]
    base_batch_size = args.base_batch_size if args.base_batch_size is not None else cfg["base_batch_size"]
    splits_root = cfg["splits_root"]

    timestamp = time.strftime("%d%m%Y_%H%M%S")
    if args.output_dir is None:
        run_name = f"run_{args.dataset}_{args.optimizer}_{timestamp}"
        output_dir = os.path.join(SCRIPT_DIR, "results", run_name)
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    log_file = open(os.path.join(output_dir, "train_log.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"================================================================")
    log(f" ACHG-CLIP Official Paper Training: {args.dataset.upper()}")
    log(f" Seed: {args.seed} | Optimizer: {args.optimizer.upper()} | LR: {args.lr}")
    log(f" Base Epochs: {base_epochs} | Base Batch Size: {base_batch_size}")
    log(f" Incremental Epochs: {args.incremental_epochs} | Inc Batch Size: {args.incremental_batch_size}")
    log(f" ACGA Weight: {args.acga_weight} | Energy Weight: {args.energy_weight}")
    log(f" Output Dir: {output_dir}")
    log(f"================================================================")

    # Load processor
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    img_transform = processor.image_processor

    # Load Dataset
    log("Loading FSCIL benchmark dataset and splits...")
    if args.dataset == "cifar100":
        dataset_stream = CIFAR100FSCIL(transforms=img_transform, root=splits_root)
    elif args.dataset == "miniimagenet":
        dataset_stream = MiniImageNetFSCIL(transforms=img_transform, root=splits_root)
    elif args.dataset == "cub200":
        dataset_stream = CUB200FSCIL(transforms=img_transform, root=splits_root)

    num_sessions = len(dataset_stream.train_stream)
    log(f"Total sessions: {num_sessions} (1 Base + {num_sessions - 1} Incremental)")
    log(f"Classes per session: {dataset_stream.num_classes_per_exp}")

    # Build Model
    log("Instantiating ACHGCLIPOfficial model (ViT-B/16 + GIN + ACGA + HGN-EC)...")
    model = ACHGCLIPOfficial(L_g=2, deep_g=12, adj_thresh=0.8).to(args.device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable_params)
    log(f"Total trainable parameters: {total_trainable:,}")

    # Class text prompts accumulator
    manual_prompt_template = "[]."
    all_seen_classes = []
    session_accuracies = []

    total_start_time = time.time()

    for session_idx in range(num_sessions):
        is_base = (session_idx == 0)
        curr_classes = dataset_stream.classes_per_exp[session_idx]
        all_seen_classes.extend(curr_classes)
        num_seen_classes = len(all_seen_classes)
        old_classes_count = num_seen_classes - len(curr_classes)

        log(f"\n----------------------------------------------------------------")
        log(f" SESSION {session_idx} {'(BASE)' if is_base else '(INCREMENTAL)'}")
        log(f" New classes: {len(curr_classes)} | Total seen classes: {num_seen_classes}")
        log(f"----------------------------------------------------------------")

        # Prepare class text prompts
        class_text_prompts = [
            manual_prompt_template.replace("[]", dataset_stream.text_label_mapping[c])
            for c in all_seen_classes
        ]
        tokens_out = processor.tokenizer(class_text_prompts, padding=True, return_tensors="pt")
        text_tokens = tokens_out["input_ids"].to(args.device)
        attn_mask = tokens_out["attention_mask"].to(args.device)

        # DataLoader
        epochs = base_epochs if is_base else args.incremental_epochs
        batch_size = base_batch_size if is_base else args.incremental_batch_size
        train_dataset = dataset_stream.train_stream[session_idx]
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=8,
            pin_memory=True
        )

        # Optimizer & Scheduler
        if args.optimizer == "lion":
            optimizer = Lion(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.SGD(trainable_params, lr=args.lr, momentum=0.9, weight_decay=1e-5)

        total_steps = max(2, (len(train_loader) // args.grad_accum + 1) * epochs)
        warmup_steps = max(1, int(0.1 * total_steps))
        if warmup_steps >= total_steps:
            warmup_steps = max(0, total_steps - 1)
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            first_cycle_steps=total_steps,
            cycle_mult=1.0,
            max_lr=args.lr,
            min_lr=args.lr * 0.01,
            warmup_steps=warmup_steps,
            gamma=1.0
        )

        # Training Loop
        model.train()
        session_start = time.time()
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_ce = 0.0
            epoch_acga = 0.0
            epoch_energy = 0.0
            batch_count = 0

            optimizer.zero_grad()
            for step, (images, targets) in enumerate(train_loader):
                images = images.to(args.device)
                targets = targets.long().to(args.device)

                logits, loss_acga, loss_energy = model(images, text_tokens, attn_mask)

                # Incremental forward: mask out previous classes from target loss
                if not is_base:
                    logits[:, :old_classes_count] = -9999.0

                loss_ce = F.cross_entropy(logits, targets)
                loss_total = loss_ce + args.acga_weight * loss_acga + args.energy_weight * loss_energy
                loss_scaled = loss_total / args.grad_accum
                loss_scaled.backward()

                if not is_base:
                    # Balance regularization
                    reg_lambda = len(curr_classes) / num_seen_classes
                    if model.g_values.grad is not None:
                        model.g_values.grad *= reg_lambda
                    if model.prompt_proj.weight.grad is not None:
                        model.prompt_proj.weight.grad *= reg_lambda
                    if model.prompt_proj.bias.grad is not None:
                        model.prompt_proj.bias.grad *= reg_lambda

                if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

                epoch_loss += loss_total.item()
                epoch_ce += loss_ce.item()
                epoch_acga += loss_acga.item()
                epoch_energy += loss_energy.item()
                batch_count += 1

            avg_loss = epoch_loss / batch_count
            avg_ce = epoch_ce / batch_count
            avg_acga = epoch_acga / batch_count
            avg_energy = epoch_energy / batch_count
            if (epoch + 1) % max(1, epochs // 3) == 0 or epoch == epochs - 1:
                log(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, ACGA: {avg_acga:.4f}, Energy: {avg_energy:.4f})")

        session_duration = time.time() - session_start
        log(f"Session {session_idx} training completed in {session_duration:.1f}s")

        # Evaluation on all seen sessions
        log(f"Evaluating across all {session_idx + 1} seen sessions...")
        eval_loaders = [
            DataLoader(dataset_stream.eval_stream[s], batch_size=args.eval_batch_size, shuffle=False, num_workers=8, pin_memory=True)
            for s in range(session_idx + 1)
        ]
        session_acc = evaluate(model, eval_loaders, text_tokens, attn_mask, args.device)
        session_accuracies.append(session_acc)
        log(f">> Session {session_idx} Accuracy: {session_acc:.2f}%")

        # Save checkpoint
        ckpt_path = os.path.join(output_dir, f"checkpoint_session_{session_idx}.pt")
        torch.save({
            "session": session_idx,
            "accuracy": session_acc,
            "model_state_dict": {k: v for k, v in model.state_dict().items() if "clip.text_model" not in k and "clip.vision_model" not in k},
            "trainable_state_dict": {
                "g_values": model.g_values.data,
                "prompt_proj": model.prompt_proj.state_dict(),
                "node_proj": model.node_proj.state_dict(),
                "gin_layers": model.gin_layers.state_dict(),
                "acga": model.acga.state_dict(),
                "hgn_ec": model.hgn_ec.state_dict()
            }
        }, ckpt_path)

    # Compute Summary Statistics
    base_acc = session_accuracies[0]
    final_acc = session_accuracies[-1]
    mean_acc = float(np.mean(session_accuracies))
    pd_drop = base_acc - final_acc
    total_time = time.time() - total_start_time

    log("\n================================================================")
    log(" FINAL EXPERIMENT SUMMARY")
    log("================================================================")
    log(f"Dataset: {args.dataset.upper()}")
    log(f"Session Accuracies: {[round(a, 2) for a in session_accuracies]}")
    log(f"Base Accuracy (Session 0): {base_acc:.2f}%")
    log(f"Final Accuracy (Session {num_sessions-1}): {final_acc:.2f}%")
    log(f"Mean Accuracy: {mean_acc:.2f}%")
    log(f"Performance Drop (ΔPD): {pd_drop:.2f}%")
    log(f"Total Execution Time: {total_time/60.0:.2f} minutes")
    log("================================================================")

    # Save eval_summary.json
    summary = {
        "dataset": args.dataset,
        "seed": args.seed,
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "base_epochs": base_epochs,
        "incremental_epochs": args.incremental_epochs,
        "session_accuracies": [round(a, 2) for a in session_accuracies],
        "base_accuracy": round(base_acc, 2),
        "final_accuracy": round(final_acc, 2),
        "mean_accuracy": round(mean_acc, 2),
        "performance_drop": round(pd_drop, 2),
        "total_time_minutes": round(total_time / 60.0, 2),
        "trainable_parameters": total_trainable
    }

    with open(os.path.join(output_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_file.close()
    return summary


if __name__ == "__main__":
    main()
