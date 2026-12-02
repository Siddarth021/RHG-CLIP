import torch
import torch.nn as nn
import sys
import yaml
import time

sys.path.insert(0, '/home/aidslab/Desktop/Madhu_codes/FSCIL/FSCIL_working/ACHG-CLIP-REPRODUCED-v1')

from data.registry import get_data_manager
from models.achg_clip import ACHGCLIP, ACHGCLIPConfig
from models.clip.clip_wrapper import CLIPConfig
from training.trainer import ACHGCLIPTrainer, TrainerConfig
from evaluation.session_evaluator import FSCILSessionEvaluator
from data.mini_imagenet_classes import get_mini_imagenet_class_names
import transformers

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

with open('configs/data/mini_imagenet.yaml', 'r') as f:
    data_cfg = yaml.safe_load(f)
with open('configs/training.yaml', 'r') as f:
    train_cfg = yaml.safe_load(f)

data_cfg['base_batch_size']['value'] = 4
manager = get_data_manager(data_cfg, data_root='datasets', synthetic=False, num_workers=4, eval_batch_size=64)

# Get class names
raw_dataset = manager.train_dataset
if hasattr(raw_dataset, 'subset') and hasattr(raw_dataset.subset, 'dataset'):
    imagefolder = raw_dataset.subset.dataset
elif hasattr(raw_dataset, 'dataset'):
    imagefolder = raw_dataset.dataset
else:
    imagefolder = raw_dataset

wordnet_ids = imagefolder.classes
class_names = get_mini_imagenet_class_names(wordnet_ids)

variant = "ViT-B/16"
hf_model_name = "openai/clip-vit-base-patch16"
processor = transformers.CLIPProcessor.from_pretrained(hf_model_name)

text_prompts = [f"a photo of a {name}" for name in class_names]
text_inputs = processor(text=text_prompts, return_tensors="pt", padding="max_length", max_length=77, truncation=True)
global_tokens = text_inputs.input_ids.to(device)

d_model = 768; d_e = 512; d_k = 64; num_heads = 12; num_layers = 12; ffn_hidden_dim = 3072

clip_cfg = CLIPConfig(
    variant=variant, d_model=d_model, d_e=d_e, d_k=d_k,
    num_heads=num_heads, num_layers=num_layers, vocab_size=49408,
    max_text_len=77, patch_dim=1, max_patches=1,
    ffn_hidden_dim=ffn_hidden_dim, dropout=0.0
)
achg_cfg = ACHGCLIPConfig(
    clip=clip_cfg,
    num_layers=num_layers,
    prompt_dim=d_model,
    node_feature_dim=d_model,
    mlp_bridge_hidden_dim=256,
    adjacency_threshold=0.8,
    gin_num_layers=4,
    gin_hidden_dim=16,
    gin_mlp_hidden_dim=16,
    acga_latent_dim=64,
    acga_encoder_num_layers=2,
    hgnec_compressed_dim=8,
)

model = ACHGCLIP(achg_cfg).to(device)
print(f"ViT-B/16 Trainable parameters: {model.num_trainable_parameters():,}")

class SimplePatchifier(nn.Module):
    def forward(self, x): return x
patchifier = SimplePatchifier().to(device)

class WrapperModel(nn.Module):
    def __init__(self, core_model, patchifier):
        super().__init__()
        self.core_model = core_model
        self.patchifier = patchifier
        self._cached_h_t = None
        self.seen_classes_mask = None

    def set_seen_classes(self, seen_classes, total_classes=100):
        mask = torch.zeros(total_classes, dtype=torch.bool, device=device)
        mask[seen_classes] = True
        self.seen_classes_mask = mask

    def forward(self, images, labels=None):
        patches = self.patchifier(images)
        num_classes = 100
        if not self.training and getattr(self, '_cached_h_t', None) is not None:
            out = self.core_model.vision_only_forward(patches, dt=0.01)
            h_v = nn.functional.normalize(out.h_vision, dim=-1)
            h_t = self._cached_h_t
        else:
            tokens = global_tokens
            out = self.core_model(patches, tokens, dt=0.01)
            h_v = nn.functional.normalize(out.h_vision, dim=-1)
            h_t = nn.functional.normalize(out.h_text, dim=-1)
            if not self.training:
                self._cached_h_t = h_t

        logit_scale = 100.0
        logits = logit_scale * h_v @ h_t.T
        if self.seen_classes_mask is not None:
            logits = logits.masked_fill(~self.seen_classes_mask, -1e9)
        return logits

eval_wrapper = WrapperModel(model, patchifier).to(device)
evaluator = FSCILSessionEvaluator(model=eval_wrapper, device=device, data_manager=manager)

session_0 = manager.get_session(0)
eval_wrapper.set_seen_classes(session_0.classes, total_classes=100)
eval_wrapper.eval()
with torch.no_grad():
    m0 = evaluator.evaluate_session(0)
print(f"Zero-shot ViT-B/16 Base Accuracy on miniImageNet: {m0['accuracy']*100:.2f}%")

# Now check ViT-L/14 zero-shot
hf_model_name_l = "openai/clip-vit-large-patch14"
processor_l = transformers.CLIPProcessor.from_pretrained(hf_model_name_l)
text_inputs_l = processor_l(text=text_prompts, return_tensors="pt", padding="max_length", max_length=77, truncation=True)
global_tokens_l = text_inputs_l.input_ids.to(device)

clip_cfg_l = CLIPConfig(
    variant="ViT-L/14", d_model=1024, d_e=768, d_k=64,
    num_heads=16, num_layers=24, vocab_size=49408,
    max_text_len=77, patch_dim=1, max_patches=1,
    ffn_hidden_dim=4096, dropout=0.0
)
achg_cfg_l = ACHGCLIPConfig(
    clip=clip_cfg_l,
    num_layers=24,
    prompt_dim=1024,
    node_feature_dim=1024,
    mlp_bridge_hidden_dim=256,
    adjacency_threshold=0.8,
    gin_num_layers=4,
    gin_hidden_dim=16,
    gin_mlp_hidden_dim=16,
    acga_latent_dim=64,
    acga_encoder_num_layers=2,
    hgnec_compressed_dim=8,
)
model_l = ACHGCLIP(achg_cfg_l).to(device)
print(f"ViT-L/14 Trainable parameters: {model_l.num_trainable_parameters():,}")

class WrapperModelL(nn.Module):
    def __init__(self, core_model, patchifier):
        super().__init__()
        self.core_model = core_model
        self.patchifier = patchifier
        self._cached_h_t = None
        self.seen_classes_mask = None

    def set_seen_classes(self, seen_classes, total_classes=100):
        mask = torch.zeros(total_classes, dtype=torch.bool, device=device)
        mask[seen_classes] = True
        self.seen_classes_mask = mask

    def forward(self, images, labels=None):
        patches = self.patchifier(images)
        num_classes = 100
        if not self.training and getattr(self, '_cached_h_t', None) is not None:
            out = self.core_model.vision_only_forward(patches, dt=0.01)
            h_v = nn.functional.normalize(out.h_vision, dim=-1)
            h_t = self._cached_h_t
        else:
            tokens = global_tokens_l
            out = self.core_model(patches, tokens, dt=0.01)
            h_v = nn.functional.normalize(out.h_vision, dim=-1)
            h_t = nn.functional.normalize(out.h_text, dim=-1)
            if not self.training:
                self._cached_h_t = h_t

        logit_scale = 100.0
        logits = logit_scale * h_v @ h_t.T
        if self.seen_classes_mask is not None:
            logits = logits.masked_fill(~self.seen_classes_mask, -1e9)
        return logits

eval_wrapper_l = WrapperModelL(model_l, patchifier).to(device)
evaluator_l = FSCILSessionEvaluator(model=eval_wrapper_l, device=device, data_manager=manager)
eval_wrapper_l.set_seen_classes(session_0.classes, total_classes=100)
eval_wrapper_l.eval()
with torch.no_grad():
    m0_l = evaluator_l.evaluate_session(0)
print(f"Zero-shot ViT-L/14 Base Accuracy on miniImageNet: {m0_l['accuracy']*100:.2f}%")
