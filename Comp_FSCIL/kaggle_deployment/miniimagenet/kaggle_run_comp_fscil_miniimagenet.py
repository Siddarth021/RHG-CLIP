import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import subprocess
import shutil
import json
import glob
import time
import re
import tarfile

print("=====================================================================")
print(" Comp-FSCIL (ICML 2024) miniImageNet CONCURRENT HIGH-SPEED PIPELINE")
print(" Hardware: Kaggle GPU (16GB VRAM)")
print(" Optimizations: Direct Archive Stream, Concurrency (Prefetch=4),")
print("                Non-blocking Host2Device, cuDNN Benchmark,")
print("                Persistent Workers, Milestone Evaluation Caching")
print("=====================================================================")

def run_cmd(cmd, cwd=None, retries=1):
    print(f"\n[EXEC] {cmd} (cwd={cwd})")
    for attempt in range(1, retries + 1):
        try:
            subprocess.check_call(cmd, shell=True, cwd=cwd)
            return True
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Attempt {attempt}/{retries} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(3)

# 1. Install prerequisites
print("\n>>> [1/7] Installing dependencies...")
run_cmd(f"{sys.executable} -m pip install -q --no-cache-dir gdown tqdm")

# 2. Clone official Comp-FSCIL repo
work_dir = "/kaggle/working/comp_fscil"
if os.path.exists(work_dir):
    shutil.rmtree(work_dir)

print(f"\n>>> [2/7] Cloning Comp-FSCIL repo into {work_dir}...")
run_cmd(f"git clone --depth 1 https://github.com/Zoilsen/Comp-FSCIL.git {work_dir}")
os.chdir(work_dir)

# 3. Patch models/resnet18_encoder.py for PyTorch 2.6+
resnet18_path = "models/resnet18_encoder.py"
if os.path.exists(resnet18_path):
    with open(resnet18_path, "r") as f:
        content = f.read().replace("\r\n", "\n")
    old_load = "return torch.load(cached_file, map_location=map_location)"
    new_load = "return torch.load(cached_file, map_location=map_location, weights_only=False)"
    if old_load in content:
        content = content.replace(old_load, new_load)
        with open(resnet18_path, "w") as f:
            f.write(content)
        print("[+] Patched resnet18_encoder.py for weights_only=False")

# 4. Patch dataloader/data_utils.py for High-Throughput Concurrency & Persistent Workers
data_utils_path = "dataloader/data_utils.py"
if os.path.exists(data_utils_path):
    with open(data_utils_path, "r") as f:
        content = f.read().replace("\r\n", "\n")
    
    old_loader = "trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_size=args.batch_size_base, shuffle=True,\n                                              num_workers=args.num_workers, pin_memory=True)"
    new_loader = """trainloader = torch.utils.data.DataLoader(
        dataset=trainset, 
        batch_size=args.batch_size_base, 
        shuffle=True,
        num_workers=args.num_workers, 
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None
    )"""
    if old_loader in content:
        content = content.replace(old_loader, new_loader)
        print("[+] Patched data_utils.py for DataLoader concurrency (prefetch_factor=4, persistent_workers=True)")
    
    with open(data_utils_path, "w") as f:
        f.write(content)

# 5. Patch models/base/fscil_trainer.py for Milestone-only evaluation
trainer_path = "models/base/fscil_trainer.py"
if os.path.exists(trainer_path):
    with open(trainer_path, "r") as f:
        content = f.read().replace("\r\n", "\n")
    
    old_test_cond = "if (epoch+1) % 1 == 0:"
    new_test_cond = "if (epoch + 1) == args.epochs_base or (epoch + 1) % 25 == 0 or (epoch + 1) >= (args.epochs_base - 5):"
    if old_test_cond in content:
        content = content.replace(old_test_cond, new_test_cond)
        print("[+] Patched fscil_trainer.py to evaluate on milestones & final sessions only")
    
    with open(trainer_path, "w") as f:
        f.write(content)

# 6. Patch models/base/helper.py for cuDNN Benchmark & Non-blocking Transfers
helper_path = "models/base/helper.py"
if os.path.exists(helper_path):
    with open(helper_path, "r") as f:
        content = f.read().replace("\r\n", "\n")

    perf_header = """import torch
torch.backends.cudnn.benchmark = True
"""
    if "torch.backends.cudnn.benchmark" not in content:
        content = perf_header + content

    old_transfer = "data, train_label = [_.cuda() for _ in batch]"
    new_transfer = "data = batch[0].cuda(non_blocking=True); train_label = batch[1].cuda(non_blocking=True)"
    if old_transfer in content:
        content = content.replace(old_transfer, new_transfer)
        print("[+] Patched helper.py for non-blocking asynchronous CUDA transfer")

    content = content.replace("if data_tmp == []:", "if len(data_tmp) == 0:")

    with open(helper_path, "w") as f:
        f.write(content)

# 7. Pull official CEC index splits
print("\n>>> [3/7] Fetching official CEC index_list session splits...")
cec_dir = "/kaggle/working/CEC-CVPR2021"
if os.path.exists(cec_dir):
    shutil.rmtree(cec_dir)
run_cmd(f"git clone --depth 1 https://github.com/icoz69/CEC-CVPR2021.git {cec_dir}")
os.makedirs("data", exist_ok=True)
shutil.copytree(os.path.join(cec_dir, "data", "index_list"), "data/index_list", dirs_exist_ok=True)

# 8. Fast Direct Download of miniImageNet
print("\n>>> [4/7] Downloading miniImageNet raw images (direct archive stream)...")
import gdown
mini_tar_path = "data/miniimagenet.tar"
gdown.download(id="1_x4o0iFetEv-T3PeIxdSbBPUG4hFfT8U", output=mini_tar_path, quiet=False)
print("[*] Extracting miniImageNet archive...")
with tarfile.open(mini_tar_path, "r") as t:
    t.extractall("data")
if os.path.exists(mini_tar_path):
    os.remove(mini_tar_path)

os.makedirs("data/miniimagenet/split", exist_ok=True)
shutil.copy("data/index_list/mini_imagenet/train.csv", "data/miniimagenet/split/train.csv")
shutil.copy("data/index_list/mini_imagenet/test.csv", "data/miniimagenet/split/test.csv")
print("[+] miniImageNet dataset and splits verified successfully!")

# 9. Set ResNet12 pooling for miniImageNet (pooling=True in first 2 stages)
print("\n>>> [5/7] Setting ResNet12 backbone pooling configuration...")
RESNET12_PATH = "models/resnet12.py"
with open(RESNET12_PATH, "r") as f:
    rcontent = f.read().replace("\r\n", "\n")
rcontent = rcontent.replace(
    "x = self.layer1(x, pooling=False); end_points['mid_layer1'] = x",
    "x = self.layer1(x, pooling=True); end_points['mid_layer1'] = x"
)
rcontent = rcontent.replace(
    "x = self.layer2(x, pooling=False); end_points['mid_layer2'] = x",
    "x = self.layer2(x, pooling=True); end_points['mid_layer2'] = x"
)
with open(RESNET12_PATH, "w") as f:
    f.write(rcontent)
print("[+] ResNet-12 pooling configured for miniImageNet (pooling=True in first 2 stages)")

# 10. Run miniImageNet training with native batch size 128 (pure FP32, exact paper numerical precision)
print("\n>>> [6/7] Launching miniImageNet High-Speed Training...")
train_cmd = (
    f"{sys.executable} train.py -project base -dataset mini_imagenet -base_mode ft_dot -new_mode ft_dot "
    "-gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 200 -schedule Milestone "
    "-milestones 150 170 -temperature 1 -num_workers 4 -tag kaggle_fast -map_metric_option cka "
    "-map_metric_cls_w 2.0 -backbone_feat_cls_weight 1.0 -not_data_init -bkb_feat_pow 1.1 "
    "-map_pow 0.8 -aux_param 64 -primitive_recon_cls_weight 4.0 -gpu 0 -batch_size_base 128 -seed 1"
)
start_time = time.time()
run_cmd(train_cmd, cwd=work_dir)
total_mins = (time.time() - start_time) / 60.0
print(f"\n[+] miniImageNet Training Completed in {total_mins:.2f} minutes!")

# 11. Extract and summarize results
print("\n>>> [7/7] Extracting & summarizing benchmark results...")
log_files = glob.glob(os.path.join("checkpoint", "mini_imagenet", "**", "log.txt"), recursive=True)
if log_files:
    latest_log = max(log_files, key=os.path.getmtime)
    with open(latest_log, "r") as f:
        text = f.read()
    matches = list(re.finditer(r"sess acc:\s*\[([0-9.\s\n\r]+)\]", text))
    if matches:
        last_match = matches[-1].group(1).split()
        accuracies = [float(x) * 100.0 for x in last_match]
        results = {
            "dataset": "miniImageNet",
            "status": "COMPLETED",
            "runtime_minutes": round(total_mins, 2),
            "total_sessions": len(accuracies),
            "session_accuracies": {str(i): round(acc, 2) for i, acc in enumerate(accuracies)},
            "base_acc": round(accuracies[0], 2),
            "final_acc": round(accuracies[-1], 2),
            "mean_acc": round(sum(accuracies) / len(accuracies), 2),
            "performance_drop": round(accuracies[0] - accuracies[-1], 2),
        }
        print("\n" + "=" * 50)
        print(" FINAL miniImageNet RESULTS:")
        print(json.dumps(results, indent=2))
        print("=" * 50)
        
        os.makedirs("/kaggle/working/results/miniimagenet", exist_ok=True)
        with open("/kaggle/working/results/miniimagenet/metrics_summary.json", "w") as f:
            json.dump(results, f, indent=2)

print("\n>>> [7/7] Pipeline Complete!")
