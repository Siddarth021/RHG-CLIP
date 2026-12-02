import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import subprocess
import shutil
import json
import glob
import time
import tarfile
import re

print("=====================================================================")
print(" Comp-FSCIL (ICML 2024) ALL DATASETS BENCHMARK ON KAGGLE")
print(" Official repo: https://github.com/Zoilsen/Comp-FSCIL")
print(" Datasets: CIFAR-100, CUB-200-2011, miniImageNet")
print(" Effective Batch Size: 128 (exact paper reproduction)")
print(" Seed: 1 (exact paper reproduction)")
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
print("\n>>> [1/7] Installing dependencies...")
run_cmd(f"{sys.executable} -m pip install -q --no-cache-dir gdown tqdm")

# 2. Clone official Comp-FSCIL repo
work_dir = "/kaggle/working/comp_fscil"
if os.path.exists(work_dir):
    shutil.rmtree(work_dir)

print(f"\n>>> [2/7] Cloning Comp-FSCIL repo into {work_dir}...")
run_cmd(f"git clone --depth 1 https://github.com/Zoilsen/Comp-FSCIL.git {work_dir}")
os.chdir(work_dir)

# Patch models/resnet18_encoder.py for PyTorch >= 2.6 compatibility
resnet18_path = "models/resnet18_encoder.py"
if os.path.exists(resnet18_path):
    with open(resnet18_path, "r") as f:
        content = f.read()
    old_load = "return torch.load(cached_file, map_location=map_location)"
    new_load = "return torch.load(cached_file, map_location=map_location, weights_only=False)"
    if old_load in content and "weights_only" not in content.split(old_load)[0][-200:]:
        content = content.replace(old_load, new_load)
        with open(resnet18_path, "w") as f:
            f.write(content)
        print("[+] Patched resnet18_encoder.py for PyTorch 2.6+ torch.load compatibility")

# Patch dataloader/cifar100/cifar.py for numpy >= 1.25 compatibility
cifar_path = "dataloader/cifar100/cifar.py"
if os.path.exists(cifar_path):
    with open(cifar_path, "r") as f:
        content = f.read()
    old_chk = "if data_tmp == []:"
    new_chk = "if len(data_tmp) == 0:"
    if old_chk in content:
        content = content.replace(old_chk, new_chk)
        with open(cifar_path, "w") as f:
            f.write(content)
        print("[+] Patched cifar.py for numpy >= 1.25 empty-list comparison compatibility")

# Patch models/base/helper.py for VRAM optimization (no_grad on attention matrix) and gradient accumulation
helper_path = "models/base/helper.py"
if os.path.exists(helper_path):
    with open(helper_path, "r") as f:
        content = f.read()

    # 1. no_grad optimization on primitive attention computation
    old_recon = """            sims = - torch.cdist(map_proto, map_proto) ** 2 # [base_class * hp * wp, base_class * hp * wp]

            sims = sims.view(args.base_class, hp*wp, args.base_class, hp*wp) # [base_class, hp*wp, base_class, hp * wp]
            
            map_label = torch.tensor(range(args.base_class)).cuda() # [base_class]
            sim_mask = F.one_hot(map_label, args.base_class) # [base_class, base_class]
            sim_mask = sim_mask.unsqueeze(1).unsqueeze(-1) # [base_class, 1, base_class, 1]

            other_sims = sims - sim_mask * 9999 # [base_class, hp*wp, base_class, hp * wp]
            other_sims = other_sims.reshape(args.base_class * hp * wp, args.base_class * hp * wp)
            
            ## soft recon ##
            atten = torch.softmax(other_sims * args.aux_param, dim=-1).detach() # [base_class * hp * wp, base_class * hp * wp]"""

    new_recon = """            with torch.no_grad():
                map_proto_d = map_proto.detach()
                sims = - torch.cdist(map_proto_d, map_proto_d) ** 2 # [base_class * hp * wp, base_class * hp * wp]
                sims = sims.view(args.base_class, hp*wp, args.base_class, hp*wp) # [base_class, hp*wp, base_class, hp * wp]
                map_label = torch.tensor(range(args.base_class), device=data.device) # [base_class]
                sim_mask = F.one_hot(map_label, args.base_class) # [base_class, base_class]
                sim_mask = sim_mask.unsqueeze(1).unsqueeze(-1) # [base_class, 1, base_class, 1]
                other_sims = sims - sim_mask * 9999 # [base_class, hp*wp, base_class, hp * wp]
                other_sims = other_sims.reshape(args.base_class * hp * wp, args.base_class * hp * wp)
                atten = torch.softmax(other_sims * args.aux_param, dim=-1) # [base_class * hp * wp, base_class * hp * wp]"""

    if old_recon in content:
        content = content.replace(old_recon, new_recon)
        print("[+] Patched helper.py for no_grad primitive attention computation")

    # 2. gradient accumulation in base_train
    old_step = """        optimizer.zero_grad()
        loss.backward()
        optimizer.step()"""

    new_step = """        accum_steps = getattr(args, 'accum_steps', 1)
        if accum_steps > 1:
            loss = loss / accum_steps
            loss.backward()
            if (i % accum_steps == 0) or (i == len(trainloader)):
                optimizer.step()
                optimizer.zero_grad()
        else:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()"""

    if old_step in content:
        content = content.replace(old_step, new_step)
        print("[+] Patched helper.py for gradient accumulation support")

    # 3. empty_cache after epoch
    old_ret = """    tl = tl.item()
    ta = ta.item()
    return tl, ta"""
    new_ret = """    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tl = tl.item()
    ta = ta.item()
    return tl, ta"""
    if old_ret in content and "empty_cache" not in content:
        content = content.replace(old_ret, new_ret)
        print("[+] Patched helper.py for torch.cuda.empty_cache()")

    # 4. comparison fix in SelectFromDefault
    if "if data_tmp == []:" in content:
        content = content.replace("if data_tmp == []:", "if len(data_tmp) == 0:")
        print("[+] Patched helper.py SelectFromDefault comparison")

    with open(helper_path, "w") as f:
        f.write(content)

# Patch train.py to add -accum_steps argument
train_path = "train.py"
if os.path.exists(train_path):
    with open(train_path, "r") as f:
        content = f.read()
    if "-accum_steps" not in content:
        target = "parser.add_argument('-batch_size_base', type=int, default=128)"
        replacement = target + "\n    parser.add_argument('-accum_steps', type=int, default=1, help='gradient accumulation steps')"
        content = content.replace(target, replacement)
        with open(train_path, "w") as f:
            f.write(content)
        print("[+] Patched train.py for -accum_steps argument")

# 3. Pull the official FSCIL session index lists
print("\n>>> [3/7] Fetching official CEC index_list session splits...")
cec_dir = "/kaggle/working/CEC-CVPR2021"
if os.path.exists(cec_dir):
    shutil.rmtree(cec_dir)
run_cmd(f"git clone --depth 1 https://github.com/icoz69/CEC-CVPR2021.git {cec_dir}")
os.makedirs("data", exist_ok=True)
shutil.copytree(os.path.join(cec_dir, "data", "index_list"), "data/index_list", dirs_exist_ok=True)

# 4. Download raw image data for CUB-200-2011 and miniImageNet
print("\n>>> [4/7] Downloading CUB-200-2011 and miniImageNet raw images (official CEC data)...")
os.makedirs("data", exist_ok=True)
CEC_DATA_FOLDER = "https://drive.google.com/drive/folders/11LxZCQj2FRCs0JTsf_dafvTHqFn2yGSN"
download_root = "data/_cec_drive_download"
os.makedirs(download_root, exist_ok=True)
if not any(glob.glob(os.path.join(download_root, "*"))):
    run_cmd(f"gdown --folder {CEC_DATA_FOLDER} -O {download_root}", retries=2)


def find_file(root, pattern):
    for dirpath, _, files in os.walk(root):
        for f in files:
            if re.search(pattern, f, re.IGNORECASE):
                return os.path.join(dirpath, f)
    return None


mini_archive = find_file(download_root, r"mini.?imagenet.*\.(tar|zip)$")
cub_archive = find_file(download_root, r"cub_200_2011.*\.(tgz|tar\.gz|zip)$")

if mini_archive and not os.path.exists("data/miniimagenet"):
    print(f"[*] Extracting {mini_archive} ...")
    if mini_archive.endswith(".tar"):
        with tarfile.open(mini_archive, "r") as t:
            t.extractall("data")
    else:
        run_cmd(f"unzip -q '{mini_archive}' -d data")

if cub_archive and not os.path.exists("data/CUB_200_2011"):
    print(f"[*] Extracting {cub_archive} ...")
    if cub_archive.endswith(".tgz") or cub_archive.endswith(".tar.gz"):
        with tarfile.open(cub_archive, "r:gz") as t:
            t.extractall("data")
    else:
        run_cmd(f"unzip -q '{cub_archive}' -d data")

# 5. Verify dataset and split paths
print("\n>>> [5/7] Verifying dataset and split paths...")
checks = [
    ("CIFAR-100 session splits", "data/index_list/cifar100/session_1.txt"),
    ("CUB-200 session splits", "data/index_list/cub200/session_1.txt"),
    ("miniImageNet session splits", "data/index_list/mini_imagenet/session_1.txt"),
    ("CUB-200 raw images", "data/CUB_200_2011/images.txt"),
    ("miniImageNet raw images", "data/miniimagenet/images"),
    ("miniImageNet split csvs", "data/miniimagenet/split/train.csv"),
]
all_passed = True
for name, path in checks:
    exists = os.path.exists(path)
    print(f"  [{'OK' if exists else 'MISSING'}] {name}: {path}")
    if not exists:
        all_passed = False

if not all_passed:
    print("\n[ERROR] Missing dataset paths. Aborting.")
    sys.exit(1)

# 6. Run benchmarks
print("\n>>> [6/7] Running official training commands per dataset...")
RESNET12_PATH = "models/resnet12.py"


def set_resnet12_pooling(enabled: bool):
    with open(RESNET12_PATH, "r") as f:
        content = f.read()
    if enabled:
        content = content.replace(
            "x = self.layer1(x, pooling=False); end_points['mid_layer1'] = x",
            "x = self.layer1(x, pooling=True); end_points['mid_layer1'] = x",
        )
        content = content.replace(
            "x = self.layer2(x, pooling=False); end_points['mid_layer2'] = x",
            "x = self.layer2(x, pooling=True); end_points['mid_layer2'] = x",
        )
    else:
        content = content.replace(
            "x = self.layer1(x, pooling=True); end_points['mid_layer1'] = x",
            "x = self.layer1(x, pooling=False); end_points['mid_layer1'] = x",
        )
        content = content.replace(
            "x = self.layer2(x, pooling=True); end_points['mid_layer2'] = x",
            "x = self.layer2(x, pooling=False); end_points['mid_layer2'] = x",
        )
    with open(RESNET12_PATH, "w") as f:
        f.write(content)


RUNS = [
    {
        "dataset": "cifar100",
        "pooling_first_two_stages": False,
        "cmd": (
            f"{sys.executable} train.py -project base -dataset cifar100 -base_mode ft_dot -new_mode ft_dot "
            "-gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 150 -schedule Milestone "
            "-milestones 70 80 -temperature 1 -num_workers 4 -tag kaggle_run -map_metric_option cka "
            "-map_metric_cls_w 2.0 -backbone_feat_cls_weight 1.0 -not_data_init -bkb_feat_pow 1.1 "
            "-map_pow 0.6 -aux_param 64 -primitive_recon_cls_weight 4.0 -gpu 0 -ft_prim_recon_tau 16.0 "
            "-ft_primitive_recon_weight 16.0 -batch_size_base 64 -accum_steps 2 -seed 1"
        ),
    },
    {
        "dataset": "cub200",
        "pooling_first_two_stages": None,
        "cmd": (
            f"{sys.executable} train.py -project base -dataset cub200 -base_mode ft_cos -new_mode ft_cos "
            "-gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 80 -schedule Milestone "
            "-milestones 15 40 60 -temperature 16 -num_workers 4 -tag kaggle_run -map_metric_option cka "
            "-map_metric_cls_w 0.01 -backbone_feat_cls_weight 1.0 -not_data_init -bkb_feat_pow 1.2 "
            "-map_pow 0.5 -aux_param 4096 -primitive_recon_cls_weight 0.001 -gpu 0 "
            "-batch_size_base 64 -accum_steps 2 -seed 1"
        ),
    },
    {
        "dataset": "mini_imagenet",
        "pooling_first_two_stages": True,
        "cmd": (
            f"{sys.executable} train.py -project base -dataset mini_imagenet -base_mode ft_dot "
            "-new_mode ft_dot -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 200 "
            "-schedule Milestone -milestones 150 170 -temperature 1 -num_workers 4 -tag kaggle_run "
            "-map_metric_option cka -map_metric_cls_w 2.0 -backbone_feat_cls_weight 1.0 -not_data_init "
            "-bkb_feat_pow 1.1 -map_pow 0.8 -aux_param 64 -primitive_recon_cls_weight 4.0 -gpu 0 "
            "-batch_size_base 64 -accum_steps 2 -seed 1"
        ),
    },
]

for run in RUNS:
    print("\n" + "=" * 70)
    print(f" LAUNCHING BENCHMARK: {run['dataset'].upper()}")
    print("=" * 70)
    if run["pooling_first_two_stages"] is not None:
        set_resnet12_pooling(run["pooling_first_two_stages"])
    run_cmd(run["cmd"], cwd=work_dir)

# 7. Parse per-dataset results out of checkpoint/<dataset>/.../log.txt and summarize
print("\n>>> [7/7] Extracting & summarizing results...")
summary_results = {}

for run in RUNS:
    dataset = run["dataset"]
    log_files = glob.glob(os.path.join("checkpoint", dataset, "**", "log.txt"), recursive=True)
    if not log_files:
        print(f"[WARN] No log.txt found for {dataset}")
        continue
    log_file = max(log_files, key=os.path.getmtime)
    with open(log_file, "r") as f:
        full_log_text = f.read()

    matches = list(re.finditer(r"sess acc:\s*\[([0-9.\s\n\r]+)\]", full_log_text))
    if not matches:
        print(f"[WARN] No 'sess acc' lines found in {log_file}")
        continue

    last_m = matches[-1]
    sess_accs = [float(x) for x in last_m.group(1).split()]

    novel_m = re.findall(r"novel acc:\s*([0-9.]+)", full_log_text)
    if novel_m:
        sess_accs.append(float(novel_m[-1]))

    session_accs_pct = {i: round(v * 100, 2) for i, v in enumerate(sess_accs)}
    base_acc = session_accs_pct[0]
    final_acc = session_accs_pct[len(session_accs_pct) - 1]
    mean_acc = round(sum(session_accs_pct.values()) / len(session_accs_pct), 2)
    pd = round(base_acc - final_acc, 2)

    summary_results[dataset] = {
        "log_file": log_file,
        "session_accuracies": session_accs_pct,
        "base_acc": base_acc,
        "final_acc": final_acc,
        "mean_acc": mean_acc,
        "performance_drop": pd,
    }

print("\n" + "=" * 80)
print(" FINAL Comp-FSCIL BENCHMARK METRICS SUMMARY")
print("=" * 80)
for d, res in summary_results.items():
    print(f"\n--- {d.upper()} ---")
    print(f"Base Accuracy:      {res['base_acc']}%")
    print(f"Final Accuracy:     {res['final_acc']}%")
    print(f"Mean Accuracy:      {res['mean_acc']}%")
    print(f"Performance Drop:   {res['performance_drop']}%")
    print(f"Session Breakdown:  {res['session_accuracies']}")

output_summary_path = "/kaggle/working/all_metrics_summary.json"
with open(output_summary_path, "w") as fp:
    json.dump(summary_results, fp, indent=2)

for run in RUNS:
    dataset = run["dataset"]
    for log_file in glob.glob(os.path.join("checkpoint", dataset, "**", "log.txt"), recursive=True):
        dest = f"/kaggle/working/{dataset}_log.txt"
        shutil.copy(log_file, dest)

print(f"\n[+] Saved summary to {output_summary_path}")
print("ALL BENCHMARK METRICS COMPLETED SUCCESSFULLY!")
