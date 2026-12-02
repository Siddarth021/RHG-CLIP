import time
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    print("Monitoring Kaggle GPU sessions for comp-fscil-cifar-100 and comp-fscil-cub-200...")
    mini_dir = r"D:\BTP_Project_final\BTP_Project_final\Comp_FSCIL\kaggle_deployment\miniimagenet"
    
    while True:
        try:
            cifar_status = api.kernels_status("gundetisiddarth/comp-fscil-cifar-100").get("status", "UNKNOWN")
            cub_status = api.kernels_status("gundetisiddarth/comp-fscil-cub-200").get("status", "UNKNOWN")
            print(f"[{time.strftime('%X')}] CIFAR-100: {cifar_status} | CUB-200: {cub_status}")
            
            if cifar_status in ["COMPLETE", "ERROR"] or cub_status in ["COMPLETE", "ERROR"]:
                print("[*] GPU slot opened up! Pushing miniImageNet kernel to Kaggle...")
                res = api.kernels_push(mini_dir)
                print(f"Push Response: {res}")
                if getattr(res, "error", None) is None:
                    print("[+] miniImageNet kernel successfully queued/started on Kaggle GPU!")
                    break
                else:
                    print(f"[*] Response error: {res.error}, retrying in 60s...")
        except Exception as e:
            print(f"Error checking status: {e}")
        
        time.sleep(60)

if __name__ == "__main__":
    main()
