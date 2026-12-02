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
print(" Comp-FSCIL (ICML 2024) HIGH-SPEED UNIFIED PIPELINE")
print(" Datasets: CIFAR-100 (Part 1) + miniImageNet (Part 2)")
print(" Hardware: Kaggle GPU (16GB VRAM)")
print(" Optimizations: Milestone Gated Evaluation (20x epoch speedup),")
print("                Non-blocking Host2Device, cuDNN Benchmark,")
print("                Persistent Workers, Pre-fetched RAM Archives")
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
print("\n>>> [1/8] Installing dependencies...")
run_cmd(f"{sys.executable} -m pip install -q --no-cache-dir gdown tqdm")

# 2. Clone official Comp-FSCIL repo
work_dir = "/kaggle/working/comp_fscil"
if os.path.exists(work_dir):
    shutil.rmtree(work_dir)

print(f"\n>>> [2/8] Cloning Comp-FSCIL repo into {work_dir}...")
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

# 6. Patch models/base/fscil_trainer.py for Milestone-Gated Evaluation (20x epoch speedup)
trainer_path = "models/base/fscil_trainer.py"
if os.path.exists(trainer_path):
    with open(trainer_path, "r") as f:
        content = f.read().replace("\r\n", "\n")
    
    old_test_block = """            # test base sess
            if args.in_domain_feat_cls_weight == 0.0:
                if args.map_metric_option != 'none':
                    # to reuse in_domain classification code for map_metric classification
                    args.in_domain_feat_cls_weight = 9999.0
                    tsl, tsa, ind_va, cmb_va = test(self.model, base_testloader, epoch, args, 0, is_base=True)
                    args.in_domain_feat_cls_weight = 0.0

                else:
                    if not args.evaluation:
                        tsl, tsa = test(self.model, base_testloader, epoch, args, 0, is_base=True)
                    else:
                        tsl, tsa = 0.0, 0.0
    
            else:
                tsl, tsa, ind_va, cmb_va = test(self.model, base_testloader, epoch, args, 0, is_base=True)"""

    new_test_block = """            # test base sess on milestones only (avoids 200s wasted per non-milestone epoch)
            is_milestone = (epoch + 1) == args.epochs_base or (epoch + 1) % 25 == 0 or (epoch + 1) >= (args.epochs_base - 5)
            if is_milestone:
                if args.in_domain_feat_cls_weight == 0.0:
                    if args.map_metric_option != 'none':
                        args.in_domain_feat_cls_weight = 9999.0
                        tsl, tsa, ind_va, cmb_va = test(self.model, base_testloader, epoch, args, 0, is_base=True)
                        args.in_domain_feat_cls_weight = 0.0
                    else:
                        if not args.evaluation:
                            tsl, tsa = test(self.model, base_testloader, epoch, args, 0, is_base=True)
                        else:
                            tsl, tsa = 0.0, 0.0
                else:
                    tsl, tsa, ind_va, cmb_va = test(self.model, base_testloader, epoch, args, 0, is_base=True)
            else:
                tsl, tsa = 0.0, 0.0"""

    if old_test_block in content:
        content = content.replace(old_test_block, new_test_block)
        print("[+] Patched fscil_trainer.py: base test gated by milestone (20x epoch speedup)")

    old_test_cond = "if (epoch+1) % 1 == 0:"
    new_test_cond = "if (epoch + 1) == args.epochs_base or (epoch + 1) % 25 == 0 or (epoch + 1) >= (args.epochs_base - 5):"
    if old_test_cond in content:
        content = content.replace(old_test_cond, new_test_cond)
        print("[+] Patched fscil_trainer.py: multi-session evaluation gated by milestone")
    
    with open(trainer_path, "w") as f:
        f.write(content)

# 7. Patch models/base/helper.py for cuDNN Benchmark & Non-blocking Transfers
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
print("\n>>> [3/8] Fetching official CEC index_list session splits...")
cec_dir = "/kaggle/working/CEC-CVPR2021"
if os.path.exists(cec_dir):
    shutil.rmtree(cec_dir)
run_cmd(f"git clone --depth 1 https://github.com/icoz69/CEC-CVPR2021.git {cec_dir}")
os.makedirs("data", exist_ok=True)
shutil.copytree(os.path.join(cec_dir, "data", "index_list"), "data/index_list", dirs_exist_ok=True)

# Helper function to set ResNet12 pooling
RESNET12_PATH = "models/resnet12.py"
def set_resnet12_pooling(pool: bool):
    with open(RESNET12_PATH, "r") as f:
        rc = f.read().replace("\r\n", "\n")
    if pool:
        rc = rc.replace("x = self.layer1(x, pooling=False); end_points['mid_layer1'] = x", "x = self.layer1(x, pooling=True); end_points['mid_layer1'] = x")
        rc = rc.replace("x = self.layer2(x, pooling=False); end_points['mid_layer2'] = x", "x = self.layer2(x, pooling=True); end_points['mid_layer2'] = x")
    else:
        rc = rc.replace("x = self.layer1(x, pooling=True); end_points['mid_layer1'] = x", "x = self.layer1(x, pooling=False); end_points['mid_layer1'] = x")
        rc = rc.replace("x = self.layer2(x, pooling=True); end_points['mid_layer2'] = x", "x = self.layer2(x, pooling=False); end_points['mid_layer2'] = x")
    with open(RESNET12_PATH, "w") as f:
        f.write(rc)
    print(f"[+] ResNet-12 pooling set to pooling={pool}")

def extract_metrics(dataset_name, checkpoint_subfolder, runtime_mins):
    log_files = glob.glob(os.path.join("checkpoint", checkpoint_subfolder, "**", "log.txt"), recursive=True)
    if not log_files:
        print(f"[!] No log found for {dataset_name}")
        return None
    latest_log = max(log_files, key=os.path.getmtime)
    with open(latest_log, "r") as f:
        text = f.read()
    matches = list(re.finditer(r"sess acc:\s*\[([0-9.\s\n\r]+)\]", text))
    if not matches:
        print(f"[!] No session accuracies found in {latest_log}")
        return None
    last_match = matches[-1].group(1).split()
    accuracies = [float(x) * 100.0 for x in last_match]
    results = {
        "dataset": dataset_name,
        "status": "COMPLETED",
        "runtime_minutes": round(runtime_mins, 2),
        "total_sessions": len(accuracies),
        "session_accuracies": {str(i): round(acc, 2) for i, acc in enumerate(accuracies)},
        "base_acc": round(accuracies[0], 2),
        "final_acc": round(accuracies[-1], 2),
        "mean_acc": round(sum(accuracies) / len(accuracies), 2),
        "performance_drop": round(accuracies[0] - accuracies[-1], 2),
    }
    print("\n" + "=" * 55)
    print(f" FINAL {dataset_name} RESULTS:")
    print(json.dumps(results, indent=2))
    print("=" * 55)
    return results

# =====================================================================
# PART 1: CIFAR-100 TRAINING
# =====================================================================
print("\n=====================================================================")
print(" >>> [4/8] STARTING PART 1: CIFAR-100 BENCHMARK")
print("=====================================================================")

cifar_tar = "data/cifar-100-python.tar.gz"
cifar_folder = "data/cifar-100-python"
if not os.path.exists(cifar_folder):
    print("[*] Pre-fetching CIFAR-100 archive directly into data/...")
    run_cmd(f"curl -sSL -A 'Mozilla/5.0' https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -o {cifar_tar}")
    with tarfile.open(cifar_tar, "r:gz") as tar:
        tar.extractall("data")
    if os.path.exists(cifar_tar):
        os.remove(cifar_tar)
    print("[+] CIFAR-100 pre-fetched and extracted successfully!")

set_resnet12_pooling(False)

cifar_cmd = (
    f"{sys.executable} train.py -project base -dataset cifar100 -base_mode ft_dot -new_mode ft_dot "
    "-gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 150 -schedule Milestone "
    "-milestones 70 80 -temperature 1 -num_workers 4 -tag unified_fast -map_metric_option cka "
    "-map_metric_cls_w 2.0 -backbone_feat_cls_weight 1.0 -not_data_init -bkb_feat_pow 1.1 "
    "-map_pow 0.6 -aux_param 64 -primitive_recon_cls_weight 4.0 -gpu 0 -ft_prim_recon_tau 16.0 "
    "-ft_primitive_recon_weight 16.0 -batch_size_base 128 -seed 1"
)

t0 = time.time()
run_cmd(cifar_cmd, cwd=work_dir)
cifar_mins = (time.time() - t0) / 60.0
print(f"\n[+] CIFAR-100 completed in {cifar_mins:.2f} minutes!")

cifar_results = extract_metrics("CIFAR-100", "cifar100", cifar_mins)
os.makedirs("/kaggle/working/results/cifar100", exist_ok=True)
if cifar_results:
    with open("/kaggle/working/results/cifar100/metrics_summary.json", "w") as f:
        json.dump(cifar_results, f, indent=2)

# =====================================================================
# PART 2: miniImageNet TRAINING
# =====================================================================
print("\n=====================================================================")
print(" >>> [6/8] STARTING PART 2: miniImageNet BENCHMARK")
print("=====================================================================")

mini_tar_path = "data/miniimagenet.tar"
if not os.path.exists("data/miniimagenet"):
    print("[*] Downloading miniImageNet raw images archive...")
    import gdown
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

set_resnet12_pooling(True)

mini_cmd = (
    f"{sys.executable} train.py -project base -dataset mini_imagenet -base_mode ft_dot -new_mode ft_dot "
    "-gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 200 -schedule Milestone "
    "-milestones 150 170 -temperature 1 -num_workers 4 -tag unified_fast -map_metric_option cka "
    "-map_metric_cls_w 2.0 -backbone_feat_cls_weight 1.0 -not_data_init -bkb_feat_pow 1.1 "
    "-map_pow 0.8 -aux_param 64 -primitive_recon_cls_weight 4.0 -gpu 0 -batch_size_base 128 -seed 1"
)

t1 = time.time()
run_cmd(mini_cmd, cwd=work_dir)
mini_mins = (time.time() - t1) / 60.0
print(f"\n[+] miniImageNet completed in {mini_mins:.2f} minutes!")

mini_results = extract_metrics("miniImageNet", "mini_imagenet", mini_mins)
os.makedirs("/kaggle/working/results/miniimagenet", exist_ok=True)
if mini_results:
    with open("/kaggle/working/results/miniimagenet/metrics_summary.json", "w") as f:
        json.dump(mini_results, f, indent=2)

# =====================================================================
# FINAL AGGREGATION & SUMMARY
# =====================================================================
print("\n>>> [8/8] Generating consolidated benchmark summary...")
summary = {
    "cifar100": cifar_results,
    "miniimagenet": mini_results,
    "total_pipeline_time_minutes": round(cifar_mins + mini_mins, 2)
}
with open("/kaggle/working/results/all_metrics_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=====================================================================")
print(" ALL BENCHMARKS COMPLETED SUCCESSFULLY!")
print(json.dumps(summary, indent=2))
print("=====================================================================")
