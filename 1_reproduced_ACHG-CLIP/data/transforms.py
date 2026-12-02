from PIL import Image
import torch
import torchvision.transforms as T
from typing import Callable

def get_transforms(dataset_name: str, is_train: bool) -> Callable:
    """
    Returns the preprocessing pipeline for the given dataset.
    
    - For fine-grained camera photo datasets (e.g. CUB-200-2011):
      Uses standard aspect-ratio preserving resize + center crop / random crop
      to prevent distorting bird anatomical proportions and maintain alignment with CLIP pretraining.
    - For native square icon datasets (CIFAR-100, miniImageNet):
      Uses standard 224x224 bicubic resize.
    """
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]
    
    name_lower = dataset_name.lower()
    is_fine_grained = "cub" in name_lower
    
    if is_fine_grained:
        if is_train:
            return T.Compose([
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                T.RandomCrop(224),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std)
            ])
        else:
            return T.Compose([
                T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std)
            ])
    else:
        # Standard square datasets (CIFAR-100, miniImageNet)
        if is_train:
            return T.Compose([
                T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std)
            ])
        else:
            return T.Compose([
                T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std)
            ])
