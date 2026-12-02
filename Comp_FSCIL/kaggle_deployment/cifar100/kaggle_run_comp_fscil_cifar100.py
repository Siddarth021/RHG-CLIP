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
print(" Comp-FSCIL (ICML 2024) CIFAR-100 ROBUST HIGH-SPEED PIPELINE")
print(" Hardware: Kaggle GPU (16GB VRAM)")
print(" Optimizations: Memory-Safe Batch (64 x 2), Persistent Workers,")
print("                Non-blocking Host2Device, cuDNN Benchmark,")
print("                In-Memory Cache, Final-Epoch Evaluation Only")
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

# 4. Patch dataloader/cifar100/cifar.py for NumPy 1.25+ compatibility
cifar_path = "dataloader/cifar100/cifar.py"
if os.path.exists(cifar_path):
    with open(cifar_path, "r") as f:
        content = f.read().replace("\r\n", "\n")
    content = content.replace("if data_tmp == []:", "if len(data_tmp) == 0:")
    with open(cifar_path, "w") as f:
        f.write(content)
    print("[+] Patched cifar.py for NumPy comparison compatibility")

# 5. Patch dataloader/data_utils.py for High-Throughput Concurrency & Persistent Workers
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

# 6. Patch models/base/fscil_trainer.py for Final-epoch-only evaluation (eliminates intermediate OOM risks & saves time)
trainer_path = "models/base/fscil_trainer.py"
if os.path.exists(trainer_path):
    with open(trainer_path, "r") as f:
        content = f.read().replace("\r\n", "\n")
    
    old_test_cond = "if (epoch+1) % 1 == 0:"
    new_test_cond = "if (epoch + 1) == args.epochs_base:"
    if old_test_cond in content:
        content = content.replace(old_test_cond, new_test_cond)
        print("[+] Patched fscil_trainer.py to evaluate on final session only")
    
    # Add empty_cache after test call
    content = content.replace(
        "tsl, tsa, ind_va, cmb_va = test(self.model, base_testloader, epoch, args, 0, is_base=True)",
        "tsl, tsa, ind_va, cmb_va = test(self.model, base_testloader, epoch, args, 0, is_base=True); torch.cuda.empty_cache()"
    )
    
    with open(trainer_path, "w") as f:
        f.write(content)

# 7. Patch models/base/helper.py for cuDNN Benchmark, Non-blocking Transfers, and Cache Management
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

# 8. Pull official CEC index splits
print("\n>>> [3/7] Fetching official CEC index_list session splits...")
cec_dir = "/kaggle/working/CEC-CVPR2021"
if os.path.exists(cec_dir):
    shutil.rmtree(cec_dir)
run_cmd(f"git clone --depth 1 https://github.com/icoz69/CEC-CVPR2021.git {cec_dir}")
os.makedirs("data", exist_ok=True)
shutil.copytree(os.path.join(cec_dir, "data", "index_list"), "data/index_list", dirs_exist_ok=True)

# 9. Pre-fetch and unpack CIFAR-100 dataset directly into data/
print("\n>>> [4/7] Pre-fetching CIFAR-100 archive to eliminate download bottlenecks...")
cifar_tar = "data/cifar-100-python.tar.gz"
cifar_folder = "data/cifar-100-python"
if not os.path.exists(cifar_folder):
    run_cmd(f"curl -sSL -A 'Mozilla/5.0' https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -o {cifar_tar}")
    print("[*] Extracting CIFAR-100 archive...")
    with tarfile.open(cifar_tar, "r:gz") as tar:
        tar.extractall("data")
    if os.path.exists(cifar_tar):
        os.remove(cifar_tar)
    print("[+] CIFAR-100 pre-fetched and extracted successfully!")

# 10. Set ResNet12 pooling for CIFAR-100 (pooling=False in first 2 stages)
print("\n>>> [5/7] Setting ResNet12 backbone pooling configuration...")
RESNET12_PATH = "models/resnet12.py"
with open(RESNET12_PATH, "r") as f:
    rcontent = f.read().replace("\r\n", "\n")
rcontent = rcontent.replace(
    "x = self.layer1(x, pooling=True); end_points['mid_layer1'] = x",
    "x = self.layer1(x, pooling=False); end_points['mid_layer1'] = x"
)
rcontent = rcontent.replace(
    "x = self.layer2(x, pooling=True); end_points['mid_layer2'] = x",
    "x = self.layer2(x, pooling=False); end_points['mid_layer2'] = x"
)
with open(RESNET12_PATH, "w") as f:
    f.write(rcontent)
print("[+] ResNet-12 pooling configured for CIFAR-100 (pooling=False in first 2 stages)")

# 11. Run CIFAR-100 training with Memory-Safe Batch (64 x 2 = 128 effective batch size, pure FP32)
print("\n>>> [6/7] Launching CIFAR-100 High-Speed Training...")
train_cmd = (
    f"{sys.executable} train.py -project base -dataset cifar100 -base_mode ft_dot -new_mode ft_dot "
    "-gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 100 -schedule Milestone "
    "-milestones 60 70 -temperature 1 -num_workers 4 -tag kaggle_fast -map_metric_option cka "
    "-map_metric_cls_w 2.0 -backbone_feat_cls_weight 1.0 -not_data_init -bkb_feat_pow 1.1 "
    "-map_pow 0.6 -aux_param 64 -primitive_recon_cls_weight 4.0 -gpu 0 -ft_prim_recon_tau 16.0 "
    "-ft_primitive_recon_weight 16.0 -batch_size_base 64 -accum_steps 2 -seed 1"
)
start_time = time.time()
run_cmd(train_cmd, cwd=work_dir)
total_mins = (time.time() - start_time) / 60.0
print(f"\n[+] CIFAR-100 Training Completed in {total_mins:.2f} minutes!")

# 12. Extract and summarize results
print("\n>>> [7/7] Extracting & summarizing benchmark results...")
log_files = glob.glob(os.path.join("checkpoint", "cifar100", "**", "log.txt"), recursive=True)
if log_files:
    latest_log = max(log_files, key=os.path.getmtime)
    with open(latest_log, "r") as f:
        text = f.read()
    
    pattern = r"sess acc:\s*\[([0-9.\s]+)\]\|\s*ind:\s*\[([0-9.\s]+)\]\|\s*cmb:\s*\[([0-9.\s]+)\]"
    matches = list(re.finditer(pattern, text))
    if matches:
        m = matches[-1]
        bkb_raw = [float(x) * 100.0 for x in m.group(1).split()]
        ind_raw = [float(x) * 100.0 for x in m.group(2).split()]
        cmb_raw = [float(x) * 100.0 for x in m.group(3).split()]
        
        def pack_head(arr):
            return {
                "session_accuracies": {str(i): round(val, 2) for i, val in enumerate(arr)},
                "base_acc": round(arr[0], 2),
                "final_acc": round(arr[-1], 2),
                "mean_acc": round(sum(arr) / len(arr), 2),
                "performance_drop": round(arr[0] - arr[-1], 2)
            }
        
        results = {
            "dataset": "CIFAR-100",
            "status": "COMPLETED",
            "runtime_minutes": round(total_mins, 2),
            "total_epochs": 100,
            "total_sessions": len(cmb_raw),
            "backbone": pack_head(bkb_raw),
            "in_domain": pack_head(ind_raw),
            "combined": pack_head(cmb_raw)
        }
        print("\n" + "=" * 50)
        print(" FINAL CIFAR-100 RESULTS:")
        print(json.dumps(results, indent=2))
        print("=" * 50)
        
        out_dir = "/kaggle/working/results/cifar100"
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "metrics_summary.json"), "w") as f:
            json.dump(results, f, indent=2)

# 13. Clean up heavy checkpoints and raw dataset to ensure small output download
print("\n[*] Cleaning up intermediate checkpoints and raw data from /kaggle/working...")
shutil.rmtree(os.path.join(work_dir, "checkpoint"), ignore_errors=True)
shutil.rmtree(os.path.join(work_dir, "data"), ignore_errors=True)
shutil.rmtree("/kaggle/working/CEC-CVPR2021", ignore_errors=True)

print("\n>>> [7/7] Pipeline Complete!")
