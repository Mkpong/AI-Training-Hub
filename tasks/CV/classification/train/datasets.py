from torchvision import datasets, transforms
from torch.utils.data import DataLoader


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def build_transforms(image_size: int, split: str):
    """
    image_size: 최종 입력 크기 (예: 224)
    split: 'train' | 'val' | 'test'
    """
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


def build_dataloader(cfg, split="train"):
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
