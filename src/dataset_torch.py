"""PyTorch Dataset, DataLoader és adatszivárgás-mentes adatbővítés (Data Augmentation)."""

from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    CLASS_TO_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    PROCESSED_DATA_DIR,
)


def get_transforms(img_size: int = IMG_SIZE, augment: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    """Visszaadja a (train_transform, eval_transform) párost.

    FONTOS: Data augmentation KIZÁRÓLAG a tanító (train) halmazon alkalmazható!
    A validációs és teszt halmaz kizárólag determinisztikus átméretezést és
    normalizálást kap az objektív kiértékelés érdekében.
    """
    if augment:
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.68, 1.0), ratio=(0.82, 1.22)),
                transforms.RandomAffine(
                    degrees=20,
                    translate=(0.10, 0.10),
                    scale=(0.85, 1.14),
                    shear=8,
                ),
                transforms.RandomPerspective(distortion_scale=0.22, p=0.35),
                transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.07),
                transforms.RandomGrayscale(p=0.18),
                transforms.RandomInvert(p=0.12),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.2, 1.4))], p=0.25),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class DashboardDataset(Dataset):
    """PyTorch Dataset a tisztított műszerfal-jelzés képekhez (opcionális RAM előbetöltéssel)."""

    def __init__(
        self,
        csv_path: Path,
        transform: transforms.Compose,
        root_dir: Path = PROCESSED_DATA_DIR,
        preload_ram: bool = True,
    ):
        self.df = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform
        self.preload_ram = preload_ram
        self.labels = [CLASS_TO_IDX[str(lbl)] for lbl in self.df["label"]]
        self.paths = [self.root_dir / str(p) for p in self.df["clean_filepath"]]
        self._images = None
        if self.preload_ram:
            self._images = []
            for p in self.paths:
                with Image.open(p) as im:
                    self._images.append(im.convert("RGB").copy())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self._images is not None:
            img = self._images[idx]
        else:
            with Image.open(self.paths[idx]) as im:
                img = im.convert("RGB")
        tensor = self.transform(img)
        return tensor, self.labels[idx]


def create_dataloaders(
    batch_size: int = 32,
    img_size: int = IMG_SIZE,
    augment: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Létrehozza a (train_loader, val_loader, test_loader) hármast."""
    train_tf, eval_tf = get_transforms(img_size=img_size, augment=augment)

    train_ds = DashboardDataset(PROCESSED_DATA_DIR / "train.csv", transform=train_tf)
    val_ds = DashboardDataset(PROCESSED_DATA_DIR / "val.csv", transform=eval_tf)
    test_ds = DashboardDataset(PROCESSED_DATA_DIR / "test.csv", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
