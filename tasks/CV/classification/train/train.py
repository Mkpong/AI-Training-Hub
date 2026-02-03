import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os

from datasets import build_dataloader_imagefolder, build_dataloader_torchvision, build_dataloader_url
from model import build_model
from trainer import train_one_epoch, evaluate
from validate import static_validate, runtime_validate

from pprint import pprint
from datetime import datetime


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_metadata(
    run_id: str,
    output_dir: str,
    cfg: dict
):
    metadata = {
        "experiment" : {
            "name": cfg["experiment"]["name"],
            "output_dir": output_dir,
            "experiment_id": run_id
        },
        "model": {
            "name": cfg["model"]["name"],
            "num_classes": cfg["dataset"]["num_classes"],
            "image_size": cfg["dataset"]["image_size"]
        }
    }

    return metadata


def main():
    cfg = load_config("../config_imagefolder.yaml")

    # Config 파일 검증 단계
    # Config = static_validate(cfg)
    # runtime_validate(Config)

    print("========================Config Information========================")
    pprint(cfg)
    print("==================================================================")

    device = torch.device(
        cfg["system"]["device"]
        if torch.cuda.is_available()
        else "cpu"
    )

    # 데이터 셋 준비 과정
    dtype = cfg["dataset"]["type"]
    if dtype == "imagefolder":
        train_loader, train_dataset = build_dataloader_imagefolder(cfg, "train")
        val_loader, val_dataset = build_dataloader_imagefolder(cfg, "val")

    elif dtype == "url":
        train_loader, train_dataset = build_dataloader_url(cfg, "train")
        val_loader, val_dataset = build_dataloader_url(cfg, "val")
        

    elif dtype == "torchvision":
        train_loader, train_dataset = build_dataloader_torchvision(cfg, "train")
        val_loader, val_dataset = build_dataloader_torchvision(cfg, "val")
    
    print(len(train_dataset))
    print(len(val_dataset))

    # Output 디렉토리 생성
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(cfg["experiment"]["output_dir"] ,cfg["experiment"]["name"], run_id)
    print("[Output Directory] : ", output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # 클래스 정의 파일 저장
    with open(os.path.join(output_dir, "class_mapping.yaml"), "w") as f:
        yaml.dump(train_dataset.class_to_idx, f)

    model = build_model(cfg).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"]
    )

    for epoch in range(cfg["training"]["epochs"]):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        print(
            f"[Epoch {epoch+1}] "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    # 학습 메타데이터 저장(추론 시 사용)
    result_metadata = save_metadata(run_id, output_dir, cfg)
    pprint(result_metadata)
    with open(os.path.join(output_dir, "metadata.yaml") , "w") as f:
        yaml.dump(result_metadata, f, sort_keys=False)

    # 학습 결과 저장
    torch.save(
        model.state_dict(),
        f"{output_dir}/model.pth"
    )


if __name__ == "__main__":
    main()