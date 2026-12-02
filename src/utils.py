"""Segédfüggvények: reprodukálhatóság, eszközkezelés, JSON/ábra mentés."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import matplotlib
if os.environ.get("DASHBOARD_GUI") != "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Rögzíti az összes véletlenszám-generátor magját a reprodukálhatóságért."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Visszaadja az elérhető legjobb gyorsítót (CUDA/ROCm, AMD DirectML, MPS vagy CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml

        if torch_directml.is_available():
            return torch_directml.device()
    except ImportError:
        pass
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_label(device: torch.device) -> str:
    """Olvasható hardver-elnevezés (pl. 'AMD Radeon RX 7800 XT (DirectML)')."""
    dev_str = str(device)
    if dev_str.startswith("cuda"):
        return f"{torch.cuda.get_device_name(0)} (CUDA/ROCm)"
    if dev_str.startswith("privateuseone"):
        try:
            import torch_directml

            clean_name = str(torch_directml.device_name(0)).replace("\x00", "").strip()
            return f"{clean_name} (DirectML)"
        except Exception:
            return "DirectML GPU"
    if dev_str.startswith("mps"):
        return "Apple Silicon GPU (MPS)"
    return "CPU"


def configure_cpu_threads() -> int:
    """Optimális CPU szálak beállítása többmagos processzorhoz."""
    n_threads = max(1, min(os.cpu_count() or 4, 8))
    torch.set_num_threads(n_threads)
    return n_threads


def configure_plot_style() -> None:
    """Egységes, publikációs minőségű matplotlib stílus beállítása."""
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.family": "DejaVu Sans",
        }
    )


def save_json(data: Dict[str, Any], path: Path) -> None:
    """JSON fájl mentése UTF-8 kódolással."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    """JSON fájl betöltése UTF-8 kódolással."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
