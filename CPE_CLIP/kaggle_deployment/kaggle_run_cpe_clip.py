import os
import sys
import subprocess
import zipfile
import shutil
import json
import glob
import time
import math

print("=====================================================================")
print(" CPE-CLIP AUTOMATED FSCIL BENCHMARK ON KAGGLE")
print(" Datasets: CIFAR-100, CUB-200, miniImageNet")
print(" Account: gundetisiddarth")
print("=====================================================================")

def run_cmd(cmd, cwd=None, retries=1):
    print(f"\n[EXEC] {cmd} (cwd={cwd})")
    for attempt in range(1, retries + 1):
        try:
            subprocess.check_call(cmd, shell=True, cwd=cwd)
            return True
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Attempt {attempt}/{retries} failed with error: {e}")
            if attempt == retries:
                raise
            time.sleep(3)

# 1. Install prerequisites
print("\n>>> [1/6] Installing dependencies...")
run_cmd(f"{sys.executable} -m pip install -q --no-cache-dir transformers gdown pandas pillow tqdm")
try:
    run_cmd(f"{sys.executable} -m pip install -q --no-cache-dir git+https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup.git")
except Exception as e:
    print(f"[WARN] git install failed ({e}), using embedded CosineAnnealingWarmupRestarts fallback.")

# 2. Setup Working Repo
work_dir = "/kaggle/working/cpe_clip"
if os.path.exists(work_dir):
    shutil.rmtree(work_dir)

print(f"\n>>> [2/6] Cloning cpe-clip repo into {work_dir}...")
run_cmd(f"git clone https://github.com/neuraptic/cpe-clip.git {work_dir}")
os.chdir(work_dir)

# Ensure cosine_annealing_warmup is available locally in workspace as fallback
cosine_warmup_code = '''import math
import torch
from torch.optim.lr_scheduler import _LRScheduler

class CosineAnnealingWarmupRestarts(_LRScheduler):
    def __init__(self, optimizer, first_cycle_steps, cycle_mult=1., max_lr=0.1, min_lr=0.001, warmup_steps=0, gamma=1., last_epoch=-1):
        assert warmup_steps < first_cycle_steps
        self.first_cycle_steps = first_cycle_steps
        self.cycle_mult = cycle_mult
        self.base_max_lr = max_lr
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.gamma = gamma
        self.cur_cycle_steps = first_cycle_steps
        self.cycle = 0
        self.step_in_cycle = last_epoch
        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self):
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self):
        if self.step_in_cycle == -1:
            return self.base_lrs
        elif self.step_in_cycle < self.warmup_steps:
            return [(self.max_lr - base_lr)*self.step_in_cycle / self.warmup_steps + base_lr for base_lr in self.base_lrs]
        else:
            return [base_lr + (self.max_lr - base_lr) * (1 + math.cos(math.pi * (self.step_in_cycle-self.warmup_steps) / (self.cur_cycle_steps - self.warmup_steps))) / 2 for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
                self.cur_cycle_steps = int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult) + self.warmup_steps
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(math.log((epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1), self.cycle_mult))
                    self.cycle = n
                    self.step_in_cycle = epoch - int(self.first_cycle_steps * (self.cycle_mult ** n - 1) / (self.cycle_mult - 1))
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult ** (n)
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch
        self.max_lr = self.base_max_lr * (self.gamma**self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr
'''
with open("cosine_annealing_warmup.py", "w") as f:
    f.write(cosine_warmup_code)

# Patch train.py for modern transformers compatibility (feature_extractor -> image_processor)
train_py_path = os.path.join(work_dir, "train.py")
with open(train_py_path, "r") as f:
    train_content = f.read()

train_content = train_content.replace(
    'img_preprocess = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16").feature_extractor',
    'clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")\nimg_preprocess = getattr(clip_proc, "image_processor", None) or getattr(clip_proc, "feature_extractor", None)'
)
with open(train_py_path, "w") as f:
    f.write(train_content)
print("[+] Patched train.py for transformers image processor compatibility")

# Patch clip_models.py and clip_models_ablated.py for modern transformers causal mask compatibility
for model_rel in ["CoLeLib/models/clip_models.py", "CoLeLib/models/clip_models_ablated.py"]:
    model_file = os.path.join(work_dir, model_rel)
    if os.path.exists(model_file):
        with open(model_file, "r") as f:
            content = f.read()
        old_target = "c_mask = self.model._build_causal_attention_mask(x.size(0), x.size(1), x.dtype).float().to(attn_mask.device)"
        new_target = """if hasattr(self.model, '_build_causal_attention_mask'):
                c_mask = self.model._build_causal_attention_mask(x.size(0), x.size(1), x.dtype).float().to(attn_mask.device)
            else:
                mask = torch.empty(x.size(0), 1, x.size(1), x.size(1), dtype=x.dtype, device=attn_mask.device)
                mask.fill_(torch.finfo(x.dtype).min)
                c_mask = mask.triu_(1).float()"""
        if old_target in content:
            content = content.replace(old_target, new_target)
            with open(model_file, "w") as f:
                f.write(content)
            print(f"[+] Patched {model_rel} for causal attention mask compatibility")

import gdown

# 3. Download Splits and Datasets from official Google Drive links
print("\n>>> [3/6] Downloading FSCIL Benchmark Splits & Datasets...")
os.makedirs("splits", exist_ok=True)
os.makedirs("data", exist_ok=True)

DOWNLOADS = [
    # Splits (each zip contains <dataset_name>/... inside)
    ("https://drive.google.com/uc?id=1TpDUpUoy6pHUShbmnaRYFs1TfydV65-e", "splits/cpe-clip-cifar100-splits.zip", "splits"),
    ("https://drive.google.com/uc?id=1JEtSvUTJfVaycysCiIgoqLexHlEeubb1", "splits/cpe-clip-cub200-splits.zip", "splits"),
    ("https://drive.google.com/uc?id=1-E_5KdghD5qyQ3mFefErn9Y-jI8iE2WZ", "splits/cpe-clip-miniimagenet-splits.zip", "splits"),
    # Raw Image Data (each zip contains <dataset_name>/... inside)
    ("https://drive.google.com/uc?id=1PumwrWQCNZTBbgW6bbZ6NDD4xyA0wGfH", "data/cub200.zip", "data"),
    ("https://drive.google.com/uc?id=1eoxn4gAJ_3823Xh4yDzhVoklANFOYgkR", "data/miniimagenet.zip", "data"),
]

for url, dest_zip, extract_to in DOWNLOADS:
    print(f"\n[*] Downloading {dest_zip}...")
    if not os.path.exists(dest_zip):
        gdown.download(url, dest_zip, quiet=False)
    
    print(f"[*] Extracting {dest_zip} to {extract_to}...")
    with zipfile.ZipFile(dest_zip, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    
    # Remove downloaded zip to save disk space
    try:
        os.remove(dest_zip)
    except Exception:
        pass
    print(f"[+] Successfully extracted {dest_zip}")

# 4. Comprehensive Validation of Dataset and Split Paths
print("\n>>> [4/6] Verifying all dataset and split directories before training...")
checks = [
    ("CIFAR-100 splits", "splits/cifar100/base_class.pkl"),
    ("CUB-200 splits", "splits/cub200/base_class.pkl"),
    ("miniImageNet splits", "splits/miniimagenet/base_class.pkl"),
    ("CUB-200 images", "data/cub200/images"),
    ("miniImageNet images", "data/miniimagenet/images"),
]

all_passed = True
for name, path in checks:
    exists = os.path.exists(path)
    status = "OK" if exists else "MISSING"
    print(f"  [{status}] {name}: {path}")
    if not exists:
        all_passed = False

if not all_passed:
    print("\n[ERROR] One or more dataset paths were not found!")
    print("Contents of splits/:", os.listdir("splits"))
    print("Contents of data/:", os.listdir("data"))
    sys.exit(1)

print("\n[SUCCESS] All datasets and splits verified successfully!")

# 5. Execute Benchmark Runs
print("\n>>> [5/6] Executing CPE-CLIP Benchmark across all 3 Datasets...")
datasets = ["cifar100", "cub200", "miniimagenet"]

for d in datasets:
    print("\n" + "="*70)
    print(f" LAUNCHING BENCHMARK: {d.upper()}")
    print("="*70)
    cmd = f"{sys.executable} train.py --dataset_name {d} --L_g 2 --deep_g 12 --n_runs 1"
    run_cmd(cmd, cwd=work_dir)

# 6. Extract and Report All Metrics
print("\n>>> [6/6] Extracting & Summarizing All Codebase Metrics...")
summary_results = {}

for f in sorted(glob.glob("temp_model_*.json")):
    print(f"Parsing result file: {f}")
    try:
        with open(f, "r") as fp:
            data = json.load(fp)
        
        d = {}
        for k, v in data.get('Acc', {}).items():
            if len(k.split('/')) == 3:
                d[k] = v
        session_accs = {i: round(v * 100, 2) for i, v in enumerate(d.values())}
        
        dataset_key = "unknown"
        for d_name in datasets:
            if d_name in f.lower():
                dataset_key = d_name
                break
                
        if session_accs:
            base_acc = session_accs[0]
            final_acc = session_accs[len(session_accs) - 1]
            mean_acc = round(sum(session_accs.values()) / len(session_accs), 2)
            pd = round(base_acc - final_acc, 2)
            summary_results[dataset_key] = {
                "file": f,
                "session_accuracies": session_accs,
                "base_acc": base_acc,
                "final_acc": final_acc,
                "mean_acc": mean_acc,
                "performance_drop": pd
            }
    except Exception as e:
        print(f"Error parsing {f}: {e}")

print("\n" + "="*80)
print(" FINAL CPE-CLIP BENCHMARK METRICS SUMMARY")
print("="*80)
for d, res in summary_results.items():
    print(f"\n--- {d.upper()} ---")
    print(f"Base Accuracy:      {res['base_acc']}%")
    print(f"Final Accuracy:     {res['final_acc']}%")
    print(f"Mean Accuracy:      {res['mean_acc']}%")
    print(f"Performance Drop:   {res['performance_drop']}%")
    print(f"Session Breakdown:  {res['session_accuracies']}")

# Save outputs to Kaggle output directory
output_summary_path = "/kaggle/working/all_metrics_summary.json"
with open(output_summary_path, "w") as fp:
    json.dump(summary_results, fp, indent=2)

for f in glob.glob("temp_model_*.json"):
    shutil.copy(f, "/kaggle/working/")

print(f"\n[+] Saved summary to {output_summary_path}")
print("ALL BENCHMARK METRICS COMPLETED SUCCESSFULLY!")
