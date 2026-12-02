import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

from models.achg_clip import ACHGCLIP, ACHGCLIPOutput
from training.optim import Lion
from training.scheduler import CosineAnnealingWarmupRestarts


class TrainerConfigError(Exception):
    pass


@dataclass
class TrainerConfig:
    lr: float = 0.000325
    weight_decay: float = 1e-3
    warmup_steps: Optional[int] = None
    restart_period: Optional[int] = None
    gradient_accumulation_steps: int = 3
    gradient_clip_max_norm: float = 4.0
    lambda_recon: float = 0.04
    lambda_adv: float = 0.04
    lambda_energy: float = 0.04
    margin: float = 0.20
    scale: float = 50.0
    label_smoothing: float = 0.1
    lambda_distill: float = 10.0
    min_lr: float = 1e-6
    incremental_lr: float = 2.75e-6
    
    def __post_init__(self):
        if self.gradient_accumulation_steps <= 0:
            raise TrainerConfigError("gradient_accumulation_steps must be > 0")


class ACHGCLIPTrainer:
    """
    Stage 9 Trainer for ACHG-CLIP.
    Responsible for:
    - Optimizer (Lion) and Scheduler (CosineAnnealingWarmupRestarts)
    - Forward pass, Loss collection and aggregation
    - Backward pass with gradient accumulation and clipping
    - Parameter freezing (CLIP backbone)
    - Checkpoint save/load
    """
    def __init__(self, model: ACHGCLIP, config: TrainerConfig, device: torch.device):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.global_step = 0
        self.epoch = 0
        
        self._freeze_clip_backbone()
        self._setup_optimizer_and_scheduler()
        
        self.use_bf16 = (self.device.type == 'cuda' and torch.cuda.is_bf16_supported())
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        self.scaler = torch.amp.GradScaler('cuda') if (not self.use_bf16 and self.device.type == 'cuda') else None

    def _freeze_clip_backbone(self):
        """Freezes the CLIP backbone parameters as required by the paper."""
        for param in self.model.clip.parameters():
            param.requires_grad = False
            
    def _setup_optimizer_and_scheduler(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = Lion(trainable_params, lr=self.config.lr, weight_decay=self.config.weight_decay)
        self.scheduler = CosineAnnealingWarmupRestarts(
            self.optimizer, 
            warmup_steps=self.config.warmup_steps, 
            restart_period=self.config.restart_period,
            max_lr=self.config.lr,
            min_lr=self.config.min_lr,
        )

    def train_mode(self, is_incremental: bool = False):
        self.model.train()
        if is_incremental:
            # Freeze BatchNorm running statistics in GIN during incremental sessions (5 samples/class)
            # to strictly prevent running variance explosion on tiny batches.
            if hasattr(self.model, 'gin'):
                self.model.gin.eval()
            # In few-shot incremental learning (5 samples/class), anchor LR to calibrated fine-tuning rate
            inc_lr = getattr(self.config, 'incremental_lr', 2.75e-6)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = inc_lr

    def eval_mode(self):
        self.model.eval()

    @torch.no_grad()
    def get_base_representation(self, global_tokens: torch.Tensor, sample_images: torch.Tensor, dt: float = 0.01):
        """
        Extracts and freezes the reference base text prompts and text features
        at the end of Session 0 to serve as the distillation anchor.
        """
        self.eval_mode()
        with torch.amp.autocast('cuda', dtype=self.amp_dtype):
            out = self.model(sample_images[:4].to(self.device), global_tokens.to(self.device), dt=dt)
            q_text = out.text.feedback["q_reshaped"].detach() if out.text.feedback["applied"] else None
            h_text = out.h_text.detach()
        return q_text, h_text

    def _compute_ce_loss(self, image_features, text_features, targets, seen_classes_mask=None, is_incremental: bool = False):
        """
        Robust Contrastive Regularization with optional Hyperspherical Angular Margin (HAM-CR).
        Computes L2 normalization in float32 with eps=1e-5 to strictly prevent FP16 zero-division NaNs.
        """
        # Safe normalization on S^{d-1}
        image_norm = (image_features.float() / image_features.float().norm(dim=-1, keepdim=True).clamp(min=1e-5)).to(image_features.dtype)
        text_norm = (text_features.float() / text_features.float().norm(dim=-1, keepdim=True).clamp(min=1e-5)).to(text_features.dtype)
        
        # Cosine similarity matrix in [-1.0, 1.0], shape: (batch_size, num_classes)
        cosine = image_norm @ text_norm.T
        
        # Margin is applied during Session 0 to establish wide angular voids; in few-shot incremental
        # sessions (5 samples), margin is zeroed to prevent over-penalizing scarce novel exemplars.
        margin = getattr(self.config, 'margin', 0.0) if not is_incremental else 0.0
        scale = getattr(self.config, 'scale', 100.0)
        label_smoothing = getattr(self.config, 'label_smoothing', 0.0)
        
        if margin > 0.0:
            target_mask = torch.zeros_like(cosine, dtype=torch.bool)
            target_mask.scatter_(1, targets.unsqueeze(1), True)
            phi = torch.clamp(cosine - margin, min=-1.0, max=1.0)
            cosine = torch.where(target_mask, phi, cosine)
            
        logits = scale * cosine
        
        if seen_classes_mask is not None:
            seen_logits = logits[:, seen_classes_mask]
            mapping = torch.full((seen_classes_mask.size(0),), -1, dtype=torch.long, device=targets.device)
            seen_indices = torch.where(seen_classes_mask)[0]
            mapping[seen_indices] = torch.arange(len(seen_indices), device=targets.device)
            local_targets = mapping[targets]
            loss_i2t = F.cross_entropy(seen_logits.float(), local_targets, label_smoothing=label_smoothing)
        else:
            loss_i2t = F.cross_entropy(logits.float(), targets, label_smoothing=label_smoothing)
            
        return loss_i2t

    def train_step(self, images: torch.Tensor, text_tokens: torch.Tensor, targets: torch.Tensor, dt: float, seen_classes_mask: Optional[torch.Tensor] = None, base_text_prompts: Optional[torch.Tensor] = None, base_text_features: Optional[torch.Tensor] = None, is_incremental: bool = False) -> Dict[str, float]:
        """
        Performs a single training step.
        Supports gradient accumulation and base knowledge distillation (KD).
        """
        images = images.to(self.device, non_blocking=True)
        text_tokens = text_tokens.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)
        
        # GTCR: Do NOT filter text_tokens! We pass ALL text tokens to generate prompts globally.
        batch_text_tokens = text_tokens
        
        # Forward pass
        with torch.amp.autocast('cuda', dtype=self.amp_dtype):
            out: ACHGCLIPOutput = self.model(images, batch_text_tokens, dt=dt)
            
            # Losses
            l_ce = self._compute_ce_loss(out.h_vision, out.h_text, targets, seen_classes_mask, is_incremental=is_incremental)
            
            # Base Prompt & Representation Distillation (KD)
            l_distill = torch.tensor(0.0, device=self.device)
            if base_text_prompts is not None and out.text.feedback["q_reshaped"] is not None:
                num_base = base_text_prompts.size(0)
                current_base_prompts = out.text.feedback["q_reshaped"][:num_base]
                l_distill = l_distill + F.mse_loss(current_base_prompts, base_text_prompts)
            if base_text_features is not None:
                num_base = base_text_features.size(0)
                h_text_norm = F.normalize(out.h_text[:num_base].float(), dim=-1)
                b_text_norm = F.normalize(base_text_features.float(), dim=-1)
                # Calibrated cosine distillation (well-conditioned without oversized scaling)
                l_distill = l_distill + (1.0 - (h_text_norm * b_text_norm).sum(dim=-1)).mean()
            
            # Sum ACGA and Energy losses from both modalities
            l_recon = out.text.acga.reconstruction_loss + out.vision.acga.reconstruction_loss
            l_adv = out.text.acga.adversarial_loss + out.vision.acga.adversarial_loss
            l_energy = out.text.hgn_ec.energy_loss + out.vision.hgn_ec.energy_loss
            
            # Total loss aggregation
            lambda_distill = getattr(self.config, 'lambda_distill', 10.0)
            total_loss = (
                l_ce + 
                self.config.lambda_recon * l_recon + 
                self.config.lambda_adv * l_adv + 
                self.config.lambda_energy * l_energy +
                lambda_distill * l_distill
            )
            
            # Normalize loss for gradient accumulation
            loss_for_backward = total_loss / self.config.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()
        
        self.global_step += 1
        
        # Step optimizer
        if self.global_step % self.config.gradient_accumulation_steps == 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_max_norm)
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                scale_after = self.scaler.get_scale()
                if scale_before <= scale_after and not is_incremental:
                    self.scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_max_norm)
                self.optimizer.step()
                if not is_incremental:
                    self.scheduler.step()
            self.optimizer.zero_grad()

            if is_incremental:
                # Strictly maintain calibrated incremental fine-tuning LR without scheduler overwrite
                inc_lr = getattr(self.config, 'incremental_lr', 2.75e-6)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = inc_lr
            
        return {
            "L_total": total_loss.item(),
            "L_CE": l_ce.item(),
            "L_recon": l_recon.item(),
            "L_adv": l_adv.item(),
            "L_energy": l_energy.item(),
            "L_distill": l_distill.item() if isinstance(l_distill, torch.Tensor) else l_distill,
        }

    def save_checkpoint(self, path: str, seed: int):
        # Filter out the massive CLIP backbone to prevent disk space exhaustion
        model_state_dict = {k: v for k, v in self.model.state_dict().items() if not k.startswith("clip.")}
        state = {
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "seed": seed,
            "config": self.config
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> int:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"], strict=False)
        if "optimizer_state_dict" in state:
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.epoch = state.get("epoch", 0)
        self.global_step = state.get("global_step", 0)
        # Note: Do not overwrite self.config completely as it may have different structure, 
        # but the provenance demands we keep track of it.
        return state.get("seed", 42)
