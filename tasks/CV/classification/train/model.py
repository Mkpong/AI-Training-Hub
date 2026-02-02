import torch.nn as nn
import torchvision.models as models

# Supported Classification Models (torchvision)
# 1. ResNet / ResNeXt / Wide-ResNet Family (model.fc)
# 2. DenseNet Family (model.classifier)
# 3. MobileNet Family (model.classifier)
# 4. EfficientNet Family (model.classifier)
# 5. Vision Transformer (ViT) Family (model.heads.head)
# 6. Swin Transformer Family (model.head)


def replace_classifier(model, num_classes):
    if hasattr(model, "fc"):  # ResNet
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif hasattr(model, "classifier"):  # DenseNet, MobileNet, EfficientNet
        if isinstance(model.classifier, nn.Sequential):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        else:
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)

    elif hasattr(model, "head"):  # Swin
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

    elif hasattr(model, "heads"):  # ViT
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)

    else:
        raise NotImplementedError("Unsupported model head type")

    return model


def build_model(cfg):
    model_name = cfg["model"]["name"]

    model_fn = getattr(models, model_name)
    model = model_fn(pretrained=cfg["model"]["pretrained"])

    model = replace_classifier(
        model,
        cfg["dataset"]["num_classes"]
    )

    return model
