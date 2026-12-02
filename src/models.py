"""5. és 7. lépés: Mélytanulási architektúrák (Saját CNN és Transfer Learning modellek).

Megvalósított modellek:
1. DashboardCNN: Saját tervezésű 4 blokkos konvolúciós hálózat (Kaiming He inicializálás,
   Batch Normalization, ReLU, MaxPooling, Global Average Pooling, Dropout).
2. ResNet18 (Transfer Learning):
   - Feature Extraction mód (`resnet18_frozen`): csak az új osztályozó fej tanul.
   - Fine-Tuning mód (`resnet18_finetuned`): a felső reziduális blokkok (layer3, layer4)
     és a fej finomhangolása alacsonyabb tanulási rátával.
3. MobileNetV3-Small (Transfer Learning - Fine-Tuning):
   - Könnyűsúlyú, beágyazott / okostelefonos futtatásra optimalizált architektúra.
"""

import os
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.config import MODELS_DIR, NUM_CLASSES

# Offline előre gyorsítótárazott torchvision súlyok elérési útja
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))


class ConvBlock(nn.Module):
    """Hatékony konvolúciós blokk: Conv2d -> (opcionális BatchNorm2d) -> ReLU -> MaxPool2d."""

    def __init__(self, in_ch: int, out_ch: int, use_batchnorm: bool = True, stride: int = 1, pool: bool = True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=not use_batchnorm)]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DashboardCNN(nn.Module):
    """Saját tervezésű 4 blokkos CNN műszerfal-piktogramok osztályozására (128x128 RGB bemenet)."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout_p: float = 0.35,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, use_batchnorm=use_batchnorm, stride=2, pool=True),    # 128 -> 32 (gyors stem)
            ConvBlock(32, 64, use_batchnorm=use_batchnorm, stride=1, pool=True),   # 32 -> 16
            ConvBlock(64, 128, use_batchnorm=use_batchnorm, stride=1, pool=True),  # 16 -> 8
            ConvBlock(128, 192, use_batchnorm=use_batchnorm, stride=1, pool=False),# 8 -> 8 (megtartja a finom Grad-CAM felbontást!)
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p * 0.5),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming (He) inicializálás ReLU aktivációkhoz a stabil gradiensáramlásért."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(feat)


def build_resnet18(
    num_classes: int = NUM_CLASSES,
    mode: str = "finetuned",
    dropout_p: float = 0.30,
) -> nn.Module:
    """Előre tanított ResNet18 transfer learninghez (`frozen` vagy `finetuned`)."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if mode == "frozen":
        # Feature extraction: teljes gerinchálózat befagyasztása
        for param in model.parameters():
            param.requires_grad = False
    elif mode == "finetuned":
        # Korai alacsony szintű szűrők (conv1, layer1) befagyasztva; layer2, layer3, layer4 és fej finomhangolva
        # a valós műszerfalak és világos/sötét piktogramok jobb általánosításáért
        for name, param in model.named_parameters():
            if name.startswith(("layer2", "layer3", "layer4")):
                param.requires_grad = True
            else:
                param.requires_grad = False
    else:
        raise ValueError(f"Ismeretlen ResNet18 mód: {mode}")

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_mobilenet_v3_small(
    num_classes: int = NUM_CLASSES,
    dropout_p: float = 0.25,
) -> nn.Module:
    """Előre tanított MobileNetV3-Small finomhangolásra (mobil / fedélzeti deploymenthez)."""
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    # Korai rétegek befagyasztása, a középső-felső blokkok (features[3:]) és a fej finomhangolása
    for idx, child in enumerate(model.features):
        requires_grad = idx >= 3
        for p in child.parameters():
            p.requires_grad = requires_grad

    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=dropout_p)
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def build_model(model_key: str, **kwargs) -> nn.Module:
    """Egységes gyár-függvény a projekt összes mélytanulási modelljéhez."""
    if model_key == "custom_cnn":
        return DashboardCNN(num_classes=NUM_CLASSES, **kwargs)
    if model_key == "resnet18_frozen":
        return build_resnet18(num_classes=NUM_CLASSES, mode="frozen", **kwargs)
    if model_key == "resnet18_finetuned":
        return build_resnet18(num_classes=NUM_CLASSES, mode="finetuned", **kwargs)
    if model_key == "mobilenet_v3_small":
        return build_mobilenet_v3_small(num_classes=NUM_CLASSES, **kwargs)
    raise ValueError(f"Ismeretlen model_key: {model_key}")


def get_target_gradcam_layer(model: nn.Module, model_key: str) -> nn.Module:
    """Visszaadja az utolsó konvolúciós réteget a Grad-CAM vizualizációhoz."""
    if model_key == "custom_cnn":
        # Utolsó ConvBlock Conv2d rétege
        return model.features[-1].block[0]
    if model_key.startswith("resnet18"):
        return model.layer4[-1].conv2
    if model_key == "mobilenet_v3_small":
        return model.features[-1][0]
    raise ValueError(f"Nincs Grad-CAM célréteg ehhez a modellhez: {model_key}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Összes és tanítható paraméterek száma."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def extract_penultimate_features(model: nn.Module, model_key: str, x: torch.Tensor) -> torch.Tensor:
    """Az utolsó rejtett réteg (embedding) vektorainak kinyerése PCA/t-SNE elemzéshez."""
    if model_key == "custom_cnn":
        return model.forward_features(x)
    if model_key.startswith("resnet18"):
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)
    if model_key == "mobilenet_v3_small":
        x = model.features(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)
    raise ValueError(f"Ismeretlen model_key: {model_key}")
