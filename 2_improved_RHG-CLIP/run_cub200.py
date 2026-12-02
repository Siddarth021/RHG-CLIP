import os
import sys
import yaml
import time
import json
import torch
import torch.nn as nn
import argparse
import shutil
from datetime import datetime

from data.registry import get_data_manager
from models.achg_clip import ACHGCLIP, ACHGCLIPConfig
from models.clip.clip_wrapper import CLIPConfig
from training.trainer import ACHGCLIPTrainer, TrainerConfig
from evaluation.session_evaluator import FSCILSessionEvaluator
import transformers

class LoggerTee:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return hasattr(self.terminal, 'isatty') and self.terminal.isatty()

MAX_TEXT_LEN = 77
VOCAB_SIZE = 49408

class SimplePatchifier(nn.Module):
    def __init__(self, patch_size=32):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, images):
        return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", action="store_true", help="Run short validation (2 base epochs, 1 inc epoch)")
    parser.add_argument("--resume_base", type=str, default="", help="Path to checkpoint to resume base training from")
    parser.add_argument("--variant", type=str, default="ViT-L/14", help="CLIP backbone variant (ViT-B/32, ViT-B/16, ViT-L/14)")
    parser.add_argument("--seed", type=int, default=123, help="Seed for class split / data manager")
    parser.add_argument("--data_root", type=str, default="./datasets", help="Path to data root directory")
    parser.add_argument("--base_epochs", type=int, default=3, help="Base epochs (overrides config)")
    parser.add_argument("--incremental_epochs", type=int, default=5, help="Incremental epochs (overrides config)")
    parser.add_argument("--base_batch_size", type=int, default=None, help="Base batch size")
    parser.add_argument("--incremental_batch_size", type=int, default=None, help="Incremental batch size")
    parser.add_argument("--num_workers", type=int, default=min(os.cpu_count() or 4, 16), help="DataLoader worker processes")
    parser.add_argument("--eval_batch_size", type=int, default=64, help="Batch size for evaluation")
    parser.add_argument("--no_pin_memory", action="store_true", help="Disable page-locked pinned memory")
    parser.add_argument("--margin", type=float, default=0.05, help="Additive angular margin m for HAM-CR")
    parser.add_argument("--scale", type=float, default=100.0, help="Logit scale s for contrastive loss")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="Label smoothing epsilon")
    parser.add_argument("--no_riemannian", action="store_true", help="Disable Riemannian spherical Hamiltonian dynamics")
    parser.add_argument("--output_dir", type=str, default="", help="Directory to save run logs and checkpoints")
    parser.add_argument("--resume_dir", type=str, default="", help="Path to a previous run directory to resume from")
    parser.add_argument("--add_base_epochs", type=int, default=0, help="Additional base epochs to train")
    parser.add_argument("--proto_gamma", type=float, default=0.0, help="Weight for multimodal prototype resonance (DM-GPR)")
    parser.add_argument("--skip_base", action="store_true", help="Skip base training if resume_base is provided")
    parser.add_argument("--lambda_recon", type=float, default=0.04, help="ACGA reconstruction loss weight")
    parser.add_argument("--lambda_adv", type=float, default=0.04, help="ACGA adversarial loss weight")
    parser.add_argument("--lambda_energy", type=float, default=0.04, help="HGN-EC energy loss weight")
    args = parser.parse_args()

    if args.output_dir:
        run_dir = args.output_dir
        os.makedirs(run_dir, exist_ok=True)
        sys.stdout = LoggerTee(os.path.join(run_dir, "train_log.txt"))
        sys.stderr = sys.stdout
        print(f"Starting CUB200 run. Logs and checkpoints will be saved to {run_dir}")

        config_dest = os.path.join(run_dir, "configs")
        os.makedirs(config_dest, exist_ok=True)
        for cfg_file in ["configs/data/cub200.yaml", "configs/training.yaml", "configs/model/clip_backbone.yaml"]:
            if os.path.exists(cfg_file):
                shutil.copy(cfg_file, config_dest)
                print(f"Copied {cfg_file} to run directory.")
    elif args.resume_dir:
        run_dir = args.resume_dir
        print(f"Resuming run in existing directory: {run_dir}")
        sys.stdout = LoggerTee(os.path.join(run_dir, "train_log.txt"))
        sys.stderr = sys.stdout
        print(f"\n--- RESUMING TRAINING ---")
    else:
        base_results_dir = os.environ.get("ACHG_RESULTS_DIR", "results")
        run_dir = os.path.join(base_results_dir, datetime.now().strftime("run_%d%m%Y_%H%M%S"))
        os.makedirs(run_dir, exist_ok=True)
        sys.stdout = LoggerTee(os.path.join(run_dir, "train_log.txt"))
        sys.stderr = sys.stdout
        print(f"Starting CUB200 run. Logs and checkpoints will be saved to {run_dir}")

        config_dest = os.path.join(run_dir, "configs")
        os.makedirs(config_dest, exist_ok=True)
        for cfg_file in ["configs/data/cub200.yaml", "configs/training.yaml", "configs/model/clip_backbone.yaml"]:
            if os.path.exists(cfg_file):
                shutil.copy(cfg_file, config_dest)
                print(f"Copied {cfg_file} to run directory.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    config_src_dir = os.path.join(run_dir, "configs") if args.resume_dir else "configs"
    
    with open(os.path.join(config_src_dir, "data", "cub200.yaml") if not args.resume_dir else os.path.join(config_src_dir, "cub200.yaml"), "r") as f:
        data_cfg = yaml.safe_load(f)
    with open(os.path.join(config_src_dir, "training.yaml"), "r") as f:
        train_cfg = yaml.safe_load(f)
    with open(os.path.join(config_src_dir, "model", "clip_backbone.yaml") if not args.resume_dir else os.path.join(config_src_dir, "clip_backbone.yaml"), "r") as f:
        model_cfg = yaml.safe_load(f)

    # Apply overrides
    if args.seed is not None:
        if isinstance(data_cfg.get("seed"), dict):
            data_cfg["seed"]["value"] = args.seed
        else:
            data_cfg["seed"] = args.seed
    if args.base_batch_size is not None:
        data_cfg["base_batch_size"]["value"] = args.base_batch_size
    if args.incremental_batch_size is not None:
        data_cfg["incremental_batch_size"]["value"] = args.incremental_batch_size
    if args.base_epochs is not None:
        data_cfg["base_epochs"]["value"] = args.base_epochs
    if args.incremental_epochs is not None:
        data_cfg["incremental_epochs"]["value"] = args.incremental_epochs

    variant = args.variant if args.variant else model_cfg.get("variant", {}).get("value", "ViT-L/14")

    # Resolve data root
    data_root = args.data_root
    if not os.path.exists(data_root):
        os.makedirs(data_root, exist_ok=True)

    print(f"\nInitializing CUB-200-2011 Data Manager with data_root={data_root}...")
    print(f"Parallel multiprocessing: {args.num_workers} workers, pin_memory={not args.no_pin_memory}, eval_batch_size={args.eval_batch_size}")
    manager = get_data_manager(
        data_cfg, 
        data_root=data_root, 
        synthetic=False,
        num_workers=args.num_workers,
        eval_batch_size=args.eval_batch_size,
        pin_memory=not args.no_pin_memory
    )

    print(f"Dataset availability: Verified.")
    print(f"Base classes (Session 0): {manager.base_classes} classes")
    print(f"Incremental classes: {manager.incremental_classes} classes total across {manager.num_sessions-1} incremental sessions")
    print(f"Total sessions: {manager.num_sessions} (1 Base Session + {manager.num_sessions-1} Incremental Sessions)")

    # Extract class names by unwrapping FSCILSubset & CUB200Dataset
    raw_dataset = manager.train_dataset
    if hasattr(raw_dataset, 'subset') and hasattr(raw_dataset.subset, 'dataset'):
        imagefolder = raw_dataset.subset.dataset
    elif hasattr(raw_dataset, 'dataset'):
        imagefolder = raw_dataset.dataset
    else:
        imagefolder = raw_dataset

    if hasattr(imagefolder, 'classes'):
        class_names = imagefolder.classes
    else:
        class_names = [f"bird species {i}" for i in range(200)]

    # Clean class names (e.g., 001.Black_footed_Albatross -> Black footed Albatross)
    cleaned_class_names = []
    for name in class_names:
        clean = name.split(".")[-1].replace("_", " ").strip()
        cleaned_class_names.append(clean)
    print(f"Extracted {len(cleaned_class_names)} species names for CUB200.")
    print(f"  First 5 species: {cleaned_class_names[:5]}")

    hf_model_map = {
        "ViT-B/32": "openai/clip-vit-base-patch32",
        "ViT-B/16": "openai/clip-vit-base-patch16",
        "ViT-L/14": "openai/clip-vit-large-patch14"
    }
    hf_model_name = hf_model_map.get(variant, "openai/clip-vit-large-patch14")
    print(f"\nLoading HuggingFace CLIPProcessor for {variant} ({hf_model_name})...")
    processor = transformers.CLIPProcessor.from_pretrained(hf_model_name)

    text_prompts = [f"a photo of a {name}, a type of bird." for name in cleaned_class_names]
    print(f"Sample CUB200 text prompts: {text_prompts[:3]}")
    text_inputs = processor(text=text_prompts, return_tensors="pt", padding="max_length", max_length=77, truncation=True)
    global_tokens = text_inputs.input_ids.to(device)

    print(f"Selected CLIP Variant: {variant}")
    if variant in ["ViT-B/32", "ViT-B/16"]:
        d_model = 768; d_e = 512; d_k = 64; num_heads = 12; num_layers = 12; ffn_hidden_dim = 3072
    elif variant == "ViT-L/14":
        d_model = 1024; d_e = 768; d_k = 64; num_heads = 16; num_layers = 24; ffn_hidden_dim = 4096
    else:
        raise ValueError(f"Unknown variant: {variant}")

    clip_cfg = CLIPConfig(
        variant=variant, d_model=d_model, d_e=d_e, d_k=d_k,
        num_heads=num_heads, num_layers=num_layers, vocab_size=VOCAB_SIZE,
        max_text_len=MAX_TEXT_LEN, patch_dim=1, max_patches=1,
        ffn_hidden_dim=ffn_hidden_dim, dropout=0.0
    )
    achg_cfg = ACHGCLIPConfig(
        clip=clip_cfg, num_layers=num_layers, prompt_dim=d_model,
        node_feature_dim=d_model, mlp_bridge_hidden_dim=128, gin_num_layers=4,
        gin_hidden_dim=16, acga_latent_dim=64, hgnec_compressed_dim=8, hgnec_restored_dim=16,
        hgnec_use_riemannian=not args.no_riemannian,
    )

    print("Building model...")
    model = ACHGCLIP(achg_cfg)
    print(f"Total trainable parameters: {model.num_trainable_parameters():,}")
    print(f"RHG-CLIP Config: HAM-CR (margin={args.margin}, scale={args.scale}, label_smoothing={args.label_smoothing}), Riemannian HGN-EC={not args.no_riemannian}")

    session_0 = manager.get_session(0)
    base_epochs = 2 if args.short else (args.base_epochs if args.base_epochs is not None else data_cfg.get("base_epochs", {}).get("value", 3))
    incremental_epochs = 1 if args.short else (args.incremental_epochs if args.incremental_epochs is not None else data_cfg.get("incremental_epochs", {}).get("value", 5))

    grad_accum = train_cfg.get("gradient_accumulation_steps", {}).get("value", 3)
    total_base_steps = (len(session_0.train_loader) // grad_accum) * base_epochs
    warmup_steps = train_cfg.get("scheduler_warmup_steps", {}).get("value", None)
    if warmup_steps is None:
        warmup_steps = max(50, int(0.05 * total_base_steps))
    restart_period = train_cfg.get("scheduler_restart_period", {}).get("value", None)
    if restart_period is None:
        restart_period = total_base_steps

    print("Setting up TrainerConfig...")
    print(f"Cosine Scheduler: {total_base_steps} total base steps, {warmup_steps} warmup steps, restart period {restart_period}")
    t_cfg = TrainerConfig(
        lr=train_cfg.get("learning_rate", {}).get("value", 0.000325),
        weight_decay=train_cfg.get("weight_decay", {}).get("value", 0.001),
        warmup_steps=warmup_steps,
        restart_period=restart_period,
        min_lr=1e-6,
        incremental_lr=1.5e-6,
        gradient_accumulation_steps=grad_accum,
        gradient_clip_max_norm=train_cfg.get("gradient_clip_max_norm", {}).get("value", 4.0),
        margin=args.margin,
        scale=args.scale,
        label_smoothing=args.label_smoothing,
        lambda_recon=args.lambda_recon,
        lambda_adv=args.lambda_adv,
        lambda_energy=args.lambda_energy,
    )

    print("Setting up Trainer...")
    trainer = ACHGCLIPTrainer(model, t_cfg, device)

    print("Setting up Patchifier...")
    patchifier = SimplePatchifier().to(device)

    def get_text_tokens(labels, device):
        return global_tokens[labels]

    class WrapperModel(nn.Module):
        def __init__(self, core_model, patchifier):
            super().__init__()
            self.core_model = core_model
            self.patchifier = patchifier
            self.seen_classes_mask = None
            self.prototypes = {}
            self.gamma = 0.5

        def set_seen_classes(self, seen_classes):
            mask = torch.zeros(len(global_tokens), dtype=torch.bool, device=device)
            mask[seen_classes] = True
            self.seen_classes_mask = mask

        def set_prototypes(self, prototypes, gamma=0.5):
            self.prototypes = prototypes
            self.gamma = gamma

        def forward(self, images, labels=None):
            patches = self.patchifier(images)
            num_classes = len(global_tokens)
            tokens = get_text_tokens(torch.arange(num_classes, device=images.device), images.device)
            out = self.core_model(patches, tokens, dt=0.01)

            h_v = nn.functional.normalize(out.h_vision.float(), dim=-1, eps=1e-5).to(out.h_vision.dtype)
            h_t = nn.functional.normalize(out.h_text.float(), dim=-1, eps=1e-5).to(out.h_text.dtype)

            if self.prototypes and self.gamma > 0.0:
                enhanced_t = h_t.clone()
                for c, proto in self.prototypes.items():
                    if c < enhanced_t.size(0):
                        p_norm = nn.functional.normalize(proto.float().to(images.device), dim=-1, eps=1e-5).to(h_t.dtype)
                        enhanced_t[c] = nn.functional.normalize(h_t[c].float() + self.gamma * p_norm.float(), dim=-1, eps=1e-5).to(h_t.dtype)
                classifier = enhanced_t
            else:
                classifier = h_t

            logit_scale = 100.0
            logits = logit_scale * h_v @ classifier.T
            if self.seen_classes_mask is not None:
                logits = logits.masked_fill(~self.seen_classes_mask, -1e9)
            return logits

    eval_wrapper = WrapperModel(model, patchifier).to(device)
    evaluator = FSCILSessionEvaluator(model=eval_wrapper, device=device, data_manager=manager)

    def extract_prototypes_from_loader(core_model, loader, target_classes, shots_per_class=5):
        proto_dict = {c: [] for c in target_classes}
        core_model.eval()
        with torch.no_grad():
            for images, targets in loader:
                images = images.to(device)
                patches = patchifier(images)
                tokens = global_tokens
                out = core_model(patches, tokens, dt=0.01)
                h_v = nn.functional.normalize(out.h_vision.float(), dim=-1, eps=1e-5)
                for feat, label in zip(h_v, targets):
                    c = label.item()
                    if c in proto_dict and len(proto_dict[c]) < shots_per_class:
                        proto_dict[c].append(feat.detach().cpu())
                if all(len(v) >= shots_per_class for v in proto_dict.values()):
                    break
        return {c: torch.stack(feats).mean(dim=0) for c, feats in proto_dict.items() if len(feats) > 0}

    # ---------------------------------------------------------
    # Base Training (Session 0)
    # ---------------------------------------------------------
    print("\n==================================================")
    print(f"SESSION 0 (BASE TRAINING) - {base_epochs} epochs")
    print("==================================================")

    best_acc = 0.0
    start_time = time.time()

    if args.resume_base and (args.skip_base or args.add_base_epochs == 0):
        print(f"Loading pre-trained base checkpoint from {args.resume_base}")
        trainer.load_checkpoint(args.resume_base)
        trainer.save_checkpoint(os.path.join(run_dir, "best_checkpoint.pt"), seed=42)
        print("Evaluating resumed base session accuracy...")
        metrics_0 = evaluator.evaluate_session(0)
        best_acc = metrics_0['accuracy']
        print(f"Base Session Resumed Accuracy: {best_acc*100:.2f}%")
    else:
        if args.resume_base:
            print(f"Resuming base training from {args.resume_base}")
            trainer.load_checkpoint(args.resume_base)

        for epoch in range(base_epochs):
            print(f"\nEpoch {epoch+1}/{base_epochs}")
            trainer.train_mode(is_incremental=False)

            batch_start_time = time.time()
            seen_classes_mask = torch.zeros(len(global_tokens), dtype=torch.bool, device=device)
            seen_classes_mask[session_0.classes if hasattr(session_0, 'classes') else list(range(manager.base_classes))] = True

            for batch_idx, (images, targets) in enumerate(session_0.train_loader):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                tokens = global_tokens
                patches = patchifier(images)
                loss_dict = trainer.train_step(patches, tokens, targets, dt=0.01, seen_classes_mask=seen_classes_mask, is_incremental=False)

                if batch_idx % 20 == 0:
                    elapsed = time.time() - batch_start_time
                    ms_per_batch = (elapsed / 20 * 1000) if batch_idx > 0 else 0
                    print(f"  Batch {batch_idx}: Total Loss = {loss_dict['L_total']:.4f} | {ms_per_batch:.1f} ms/batch")
                    batch_start_time = time.time()

                if batch_idx > 0 and batch_idx % 500 == 0:
                    torch.cuda.empty_cache()

            print("  Evaluating base session accuracy...")
            metrics_0 = evaluator.evaluate_session(0)
            acc = metrics_0['accuracy']
            print(f"  Epoch {epoch+1} Accuracy: {acc:.4f}")

            trainer.epoch = epoch + 1
            trainer.save_checkpoint(os.path.join(run_dir, "latest_checkpoint.pt"), seed=42)

            if acc > best_acc:
                best_acc = acc
                trainer.save_checkpoint(os.path.join(run_dir, "best_checkpoint.pt"), seed=42)
                print(f"  --> New best accuracy! Saved best_checkpoint.pt")

            if (epoch + 1) % 5 == 0:
                trainer.save_checkpoint(os.path.join(run_dir, f"epoch_{epoch+1}.pt"), seed=42)

    end_time = time.time()
    print(f"\nSession 0 Training completed in {end_time - start_time:.2f} seconds.")

    # Load best checkpoint for base session to extract reference base representation
    trainer.load_checkpoint(os.path.join(run_dir, "best_checkpoint.pt"))
    sample_images, _ = next(iter(session_0.train_loader))
    base_q_text, base_h_text = trainer.get_base_representation(global_tokens, sample_images)
    print("Extracted and anchored reference base representations for incremental distillation.")

    # Extract base visual prototypes (5 shots per class)
    base_classes_list = manager.class_ordering[:manager.base_classes]
    all_prototypes = extract_prototypes_from_loader(model, session_0.train_loader, base_classes_list, shots_per_class=5)
    print(f"Extracted {len(all_prototypes)} base visual prototypes (5 shots per class).")
    
    # Evaluate base session with prototypes
    eval_wrapper.set_prototypes(all_prototypes, gamma=args.proto_gamma)
    metrics_0_proto = evaluator.evaluate_session(0)
    print(f"Session 0 Accuracy (with Prototype Resonance gamma={args.proto_gamma}): {metrics_0_proto['accuracy']*100:.2f}%")
    accuracies = {0: metrics_0_proto['accuracy']}

    # ---------------------------------------------------------
    # Incremental Sessions (1-10)
    # ---------------------------------------------------------
    print("\n--- Starting Incremental Training & Evaluation ---")

    for session_idx in range(1, manager.num_sessions):
        print(f"\n==================================================")
        print(f"SESSION {session_idx}")
        print(f"==================================================")

        prev_session_ckpt = os.path.join(run_dir, f"session_{session_idx-1}.pt")
        if session_idx == 1:
            prev_session_ckpt = os.path.join(run_dir, "best_checkpoint.pt")

        print(f"Loading checkpoint from: {prev_session_ckpt}")
        trainer.load_checkpoint(prev_session_ckpt)

        session_data = manager.get_session(session_idx)

        # Build cumulative seen classes mask for this session
        num_seen = manager.base_classes + session_idx * manager.classes_per_session
        seen_classes = manager.class_ordering[:num_seen]
        seen_classes_mask = torch.zeros(len(global_tokens), dtype=torch.bool, device=device)
        seen_classes_mask[seen_classes] = True

        print(f"Training on session {session_idx} ({len(session_data.classes)} classes, cumulative seen={num_seen})...")
        trainer.train_mode(is_incremental=True)

        for epoch in range(incremental_epochs):
            batch_start_time = time.time()
            for batch_idx, (images, targets) in enumerate(session_data.train_loader):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                tokens = global_tokens
                patches = patchifier(images)
                loss_dict = trainer.train_step(
                    patches, tokens, targets, dt=0.01,
                    seen_classes_mask=seen_classes_mask,
                    base_text_prompts=base_q_text,
                    base_text_features=base_h_text,
                    is_incremental=True
                )

                if batch_idx % 20 == 0:
                    elapsed = time.time() - batch_start_time
                    ms_per_batch = (elapsed / 20 * 1000) if batch_idx > 0 else 0
                    print(f"  Batch {batch_idx}: Total Loss = {loss_dict['L_total']:.4f} | {ms_per_batch:.1f} ms/batch")
                    batch_start_time = time.time()

        curr_session_ckpt = os.path.join(run_dir, f"session_{session_idx}.pt")
        trainer.save_checkpoint(curr_session_ckpt, seed=42)
        print(f"Saved checkpoint to {curr_session_ckpt}")

        # Extract prototypes for this session's novel classes (5 shots per class)
        new_prototypes = extract_prototypes_from_loader(model, session_data.train_loader, session_data.classes, shots_per_class=5)
        all_prototypes.update(new_prototypes)
        print(f"Updated prototype memory: {len(all_prototypes)} total classes cached.")

        # Evaluate cumulative classes with prototype resonance
        eval_wrapper.set_prototypes(all_prototypes, gamma=args.proto_gamma)
        print(f"Evaluating cumulative classes...")
        metrics = evaluator.evaluate_session(session_idx)
        print(f"Cumulative accuracy (DM-GPR gamma={args.proto_gamma}): {metrics['accuracy']*100:.2f}%")
        accuracies[session_idx] = metrics['accuracy']

    print("\nValidation Complete.")

    a_base = accuracies[0]
    a_last = accuracies[manager.num_sessions - 1]
    pd = a_base - a_last
    mean_acc = sum(accuracies.values()) / len(accuracies)
    total_runtime = time.time() - start_time

    final_metrics = {
        "Base accuracy (A_base)": a_base,
        "Accuracy after every incremental session": accuracies,
        "A_last": a_last,
        "Mean accuracy": mean_acc,
        "Performance Drop (PD)": pd,
        "Runtime": total_runtime,
        "Exact configuration used": {
            "Data Config": data_cfg,
            "Train Config": train_cfg,
        }
    }

    print("\n" + "="*60)
    print("--- FINAL EXPERIMENTAL RESULTS ---")
    print("="*60)
    print(f"Backbone Variant : {variant}")
    seed_val = data_cfg.get('seed', {}).get('value', 42) if isinstance(data_cfg.get('seed'), dict) else data_cfg.get('seed', 42)
    print(f"Random Seed      : {seed_val}")
    print(f"Base Accuracy    : {a_base*100:.2f}%")
    print(f"Final Accuracy   : {a_last*100:.2f}%")
    print(f"Performance Drop : {pd*100:.2f}%")
    print(f"Mean Accuracy    : {mean_acc*100:.2f}%")
    print(f"Total Runtime    : {total_runtime:.1f}s")
    print("\nSession Accuracies:")
    for s_idx in sorted(accuracies.keys()):
        print(f"  Session {s_idx}: {accuracies[s_idx]*100:.2f}%")
    print("="*60 + "\n")

    with open(os.path.join(run_dir, "eval_summary.json"), "w") as f:
        json.dump(final_metrics, f, indent=4)

if __name__ == "__main__":
    main()
