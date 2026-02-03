from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import os
import urllib.request
import tarfile
import zipfile


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def build_transforms(image_size: int, split: str):
    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.08, 1.0),   # ImageNet 표준
                ratio=(3/4, 4/3)
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ])

    else:  # val / test / inference
        return transforms.Compose([
            transforms.Resize(image_size + 32),  # 보통 256
            transforms.CenterCrop(image_size),   # 정확히 224×224
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ])


def build_dataloader_imagefolder(cfg, split="train"):
    transform = build_transforms(
        cfg["dataset"]["image_size"],
        split=split
    )

    path = (
        cfg["dataset"]["train_dir"]
        if split == "train"
        else cfg["dataset"]["val_dir"]
    )

    dataset = datasets.ImageFolder(
        root=path,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=(split == "train"),
        num_workers=cfg["dataset"].get("num_workers", 4),
        pin_memory=True,
        drop_last=(split == "train")
    )

    return loader, dataset

def build_dataloader_torchvision(cfg, split="train"):
    transform = build_transforms(
        cfg["dataset"]["image_size"],
        split=split
    )

    dataset_name = cfg["dataset"]["name"]
    root = cfg["dataset"]["root_dir"]
    download = cfg["dataset"].get("download", True)

    # 🔥 핵심: 문자열 → Dataset 클래스
    try:
        DatasetClass = getattr(datasets, dataset_name)
    except AttributeError:
        raise ValueError(f"torchvision.datasets has no dataset named '{dataset_name}'")

    # train / split 인자 처리
    kwargs = {
        "root": root,
        "download": download,
        "transform": transform,
    }

    # torchvision dataset마다 split 방식이 다름
    if "train" in DatasetClass.__init__.__code__.co_varnames:
        kwargs["train"] = (split == "train")
    elif "split" in DatasetClass.__init__.__code__.co_varnames:
        kwargs["split"] = split
    else:
        raise ValueError(
            f"{dataset_name} does not support 'train' or 'split' argument"
        )

    dataset = DatasetClass(**kwargs)

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=(split == "train"),
        num_workers=cfg["dataset"].get("num_workers", 4),
        pin_memory=True,
        drop_last=(split == "train")
    )

    return loader, dataset


def build_dataloader_url(cfg, split="train"):
    dataset_cfg = cfg["dataset"]
    url = dataset_cfg["url"]
    root = dataset_cfg["root_dir"]

    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "val")

    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        dataset_cfg["train_dir"] = train_dir
        dataset_cfg["val_dir"] = val_dir

    else:
        os.makedirs(root, exist_ok=True)

        filename = os.path.basename(url)
        archive_path = os.path.join(root, filename)

        print(f"[Dataset] Downloading: {url}")
        urllib.request.urlretrieve(url, archive_path)

        print(f"[Dataset] Extracting: {filename}")

        if filename.endswith((".tar.gz", ".tgz", ".tar", ".tar.xz", ".tar.bz2")):
            with tarfile.open(archive_path, "r:*") as tar:
                tar.extractall(root)

        elif filename.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as z:
                z.extractall(root)

        else:
            raise ValueError(f"Unsupported archive format: {filename}")


    # Data Loader 부분 로직
    transform = build_transforms(
        cfg["dataset"]["image_size"],
        split=split
    )

    path = train_dir if split == "train" else val_dir

    dataset = datasets.ImageFolder(
        root=path,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=(split == "train"),
        num_workers=cfg["dataset"].get("num_workers", 4),
        pin_memory=True,
        drop_last=(split == "train")
    )

    return loader, dataset