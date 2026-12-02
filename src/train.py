"""6. és 7. lépés: Mélytanulási modellek tanítása, transfer learning és hiperparaméter-kísérletek.

Dokumentált tanítási elemek:
- Loss függvény: CrossEntropyLoss (label_smoothing=0.05 a jobb kalibrációért)
- Optimalizálók: AdamW (weight decay) és SGD (momentum=0.9) összehasonlítása
- Tanulási ráta ütemezés: CosineAnnealingLR
- Regularizáció: BatchNorm, Dropout, Weight Decay, Data Augmentation, Early Stopping
- Modellválasztás kizárólag a validációs (val) halmaz alapján (a test halmaz érintetlen!)
"""

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    FIGURES_DIR,
    IMG_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.dataset_torch import create_dataloaders
from src.models import build_model, count_parameters
from src.utils import configure_cpu_threads, configure_plot_style, get_device, get_device_label, load_json, save_json, seed_everything


@dataclass
class TrainConfig:
    run_name: str
    model_key: str
    epochs: int = 14
    batch_size: int = 32
    optimizer: str = "adamw"  # "adamw" vagy "sgd"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    augment: bool = True
    dropout_p: float = 0.35
    patience: int = 5
    seed: int = RANDOM_SEED


def _evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []
    n_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            bs = images.size(0)
            total_loss += loss.item() * bs
            n_samples += bs
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(1, n_samples)
    acc = float(accuracy_score(all_targets, all_preds))
    f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return avg_loss, acc, f1


def train_single_model(cfg: TrainConfig, save_checkpoint: bool = True) -> Dict[str, object]:
    """Betanít egy modellt a megadott konfigurációval, Early Stopping-gal és history mentéssel."""
    ensure_directories()
    seed_everything(cfg.seed)
    configure_cpu_threads()
    device = get_device()
    device_label = get_device_label(device)
    is_dml = str(device).startswith("privateuseone")

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=cfg.batch_size,
        img_size=IMG_SIZE,
        augment=cfg.augment,
    )

    model = build_model(cfg.model_key, dropout_p=cfg.dropout_p).to(device)
    param_info = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if cfg.optimizer.lower() == "adamw":
        optimizer = torch.optim.AdamW(
            trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay, foreach=(not is_dml)
        )
    elif cfg.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(
            trainable_params,
            lr=cfg.lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=cfg.weight_decay,
            foreach=(not is_dml),
        )
    else:
        raise ValueError(f"Nem támogatott optimalizáló: {cfg.optimizer}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.02)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1_macro": [],
        "lr": [],
        "epoch_time_sec": [],
    }

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    t_start = time.perf_counter()

    print(
        f"\n[Train] === {cfg.run_name} ({cfg.model_key}) === | Device: {device_label} | "
        f"Params: {param_info['trainable_params']:,}/{param_info['total_params']:,} | "
        f"Opt: {cfg.optimizer.upper()} lr={cfg.lr} | Aug={cfg.augment} | Dropout={cfg.dropout_p}",
        flush=True,
    )

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            if not is_dml:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += bs

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        val_loss, val_acc, val_f1 = _evaluate_loader(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["val_f1_macro"].append(round(val_f1, 4))
        history["lr"].append(round(current_lr, 6))
        history["epoch_time_sec"].append(round(ep_sec, 2))

        improved = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            marker = "*"
        else:
            no_improve += 1
            marker = ""

        print(
            f"  Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_sec:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} {marker}",
            flush=True,
        )

        if no_improve >= cfg.patience:
            print(f"  -> Early stopping aktiválódott a(z) {epoch}. epochban (legjobb: {best_epoch}. epoch).", flush=True)
            break

    total_time = time.perf_counter() - t_start

    ckpt_path: Optional[Path] = None
    if save_checkpoint and best_state is not None:
        ckpt_path = MODELS_DIR / f"{cfg.run_name}.pt"
        torch.save(
            {
                "run_name": cfg.run_name,
                "model_key": cfg.model_key,
                "config": asdict(cfg),
                "param_info": param_info,
                "best_epoch": best_epoch,
                "best_val_f1_macro": round(best_val_f1, 4),
                "best_val_loss": round(best_val_loss, 4),
                "state_dict": best_state,
            },
            ckpt_path,
        )

    result = {
        "run_name": cfg.run_name,
        "model_key": cfg.model_key,
        "device": device_label,
        "config": asdict(cfg),
        "param_info": param_info,
        "best_epoch": best_epoch,
        "best_val_acc": round(float(history["val_acc"][best_epoch - 1]), 4),
        "best_val_f1_macro": round(best_val_f1, 4),
        "best_val_loss": round(best_val_loss, 4),
        "final_train_acc": history["train_acc"][best_epoch - 1],
        "overfitting_gap": round(float(history["train_acc"][best_epoch - 1] - history["val_acc"][best_epoch - 1]), 4),
        "total_train_time_sec": round(total_time, 2),
        "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    save_json(result, METRICS_DIR / f"train_history_{cfg.run_name}.json")
    return result


def plot_learning_curves(results: List[Dict[str, object]], filename: str, title: str) -> None:
    """Összehasonlító learning curve (Loss és Accuracy) ábrázolása."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for idx, res in enumerate(results):
        hist = res["history"]
        ep = hist["epoch"]
        col = palette[idx % len(palette)]
        name = str(res["run_name"])

        axes[0].plot(ep, hist["train_loss"], linestyle="--", color=col, alpha=0.65, label=f"{name} (train)")
        axes[0].plot(ep, hist["val_loss"], linestyle="-", linewidth=2.0, color=col, label=f"{name} (val)")

        axes[1].plot(ep, hist["train_acc"], linestyle="--", color=col, alpha=0.65, label=f"{name} (train)")
        axes[1].plot(ep, hist["val_acc"], linestyle="-", linewidth=2.0, color=col, label=f"{name} (val)")

    axes[0].set_title("Tanítási és validációs veszteség (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=7.5, ncol=1)

    axes[1].set_title("Tanítási és validációs pontosság (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.03)
    axes[1].legend(fontsize=7.5, ncol=1)

    fig.suptitle(title, fontsize=12.5, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def _train_or_load(cfg: TrainConfig, save_checkpoint: bool, skip_existing: bool) -> Dict[str, object]:
    """Ha `skip_existing=True` és a futás eredménye már létezik, visszatölti újratanítás nélkül."""
    hist_path = METRICS_DIR / f"train_history_{cfg.run_name}.json"
    ckpt_path = MODELS_DIR / f"{cfg.run_name}.pt"
    if skip_existing and hist_path.exists() and (not save_checkpoint or ckpt_path.exists()):
        print(f"\n[Train] -> {cfg.run_name} már lementve, betöltés ({hist_path.name}).", flush=True)
        return load_json(hist_path)
    return train_single_model(cfg, save_checkpoint=save_checkpoint)


def run_all_training_experiments(skip_existing: bool = False) -> Dict[str, object]:
    """Lefuttatja a fő mélytanulási modellek tanítását és a hiperparaméter/ablációs kísérleteket."""
    ensure_directories()

    # GPU (pl. AMD Radeon RX 7800 XT 16 GB / CUDA) esetén nagyobb batch_size a jobb kihasználásért
    is_gpu = str(get_device()) != "cpu"
    bs = 128 if is_gpu else 64

    # 1. Fő modellek (összehasonlítás: Saját CNN vs Transfer Learning Feature Extraction vs Fine-Tuning)
    main_configs = [
        TrainConfig(
            run_name="custom_cnn",
            model_key="custom_cnn",
            epochs=16,
            batch_size=bs,
            optimizer="adamw",
            lr=2.0e-3 if is_gpu else 1.5e-3,
            weight_decay=1e-4,
            augment=True,
            dropout_p=0.35,
            patience=5,
        ),
        TrainConfig(
            run_name="resnet18_frozen",
            model_key="resnet18_frozen",
            epochs=12,
            batch_size=bs,
            optimizer="adamw",
            lr=2.5e-3 if is_gpu else 2.0e-3,
            weight_decay=1e-4,
            augment=True,
            dropout_p=0.30,
            patience=4,
        ),
        TrainConfig(
            run_name="resnet18_finetuned",
            model_key="resnet18_finetuned",
            epochs=16,
            batch_size=bs,
            optimizer="adamw",
            lr=4e-4 if is_gpu else 3.5e-4,
            weight_decay=2e-4,
            augment=True,
            dropout_p=0.30,
            patience=5,
        ),
        TrainConfig(
            run_name="mobilenet_v3_small",
            model_key="mobilenet_v3_small",
            epochs=16,
            batch_size=bs,
            optimizer="adamw",
            lr=1.2e-3 if is_gpu else 1.0e-3,
            weight_decay=1e-4,
            augment=True,
            dropout_p=0.25,
            patience=5,
        ),
    ]

    main_results = [_train_or_load(cfg, save_checkpoint=True, skip_existing=skip_existing) for cfg in main_configs]
    plot_learning_curves(
        main_results,
        filename="06_learning_curves_main_models.png",
        title="Fő mélytanulási modellek tanulási görbéi (Saját CNN vs Transfer Learning)",
    )

    # 2. Hiperparaméter és regularizációs ablációs vizsgálat (6. követelmény)
    # SGD vs AdamW, valamint Data Augmentation + Dropout hatása a bias-variance egyensúlyra
    ablation_configs = [
        TrainConfig(
            run_name="ablation_cnn_sgd",
            model_key="custom_cnn",
            epochs=12,
            batch_size=bs,
            optimizer="sgd",
            lr=2.5e-2,
            weight_decay=1e-4,
            augment=True,
            dropout_p=0.35,
            patience=5,
        ),
        TrainConfig(
            run_name="ablation_cnn_no_reg",
            model_key="custom_cnn",
            epochs=12,
            batch_size=bs,
            optimizer="adamw",
            lr=2.0e-3 if is_gpu else 1.5e-3,
            weight_decay=0.0,
            augment=False,
            dropout_p=0.0,
            patience=5,
        ),
    ]
    ablation_results = [_train_or_load(cfg, save_checkpoint=False, skip_existing=skip_existing) for cfg in ablation_configs]
    plot_learning_curves(
        [main_results[0]] + ablation_results,
        filename="07_learning_curves_ablation.png",
        title="Hiperparaméter és regularizációs kísérlet (AdamW vs SGD, Augmentation+Dropout hatása)",
    )

    # Validáció alapú modellválasztási összefoglaló
    all_summary = {
        "main_models": [
            {
                "run_name": r["run_name"],
                "model_key": r["model_key"],
                "total_params": r["param_info"]["total_params"],
                "trainable_params": r["param_info"]["trainable_params"],
                "best_epoch": r["best_epoch"],
                "final_train_acc": r["final_train_acc"],
                "best_val_acc": r["best_val_acc"],
                "best_val_f1_macro": r["best_val_f1_macro"],
                "best_val_loss": r["best_val_loss"],
                "overfitting_gap": r["overfitting_gap"],
                "total_train_time_sec": r["total_train_time_sec"],
            }
            for r in main_results
        ],
        "ablation_study": [
            {
                "run_name": r["run_name"],
                "optimizer": r["config"]["optimizer"],
                "lr": r["config"]["lr"],
                "augment": r["config"]["augment"],
                "dropout_p": r["config"]["dropout_p"],
                "final_train_acc": r["final_train_acc"],
                "best_val_acc": r["best_val_acc"],
                "best_val_f1_macro": r["best_val_f1_macro"],
                "overfitting_gap": r["overfitting_gap"],
                "total_train_time_sec": r["total_train_time_sec"],
            }
            for r in [main_results[0]] + ablation_results
        ],
    }
    save_json(all_summary, METRICS_DIR / "training_summary.json")
    print("\n[Train] Minden modell és ablációs kísérlet sikeresen lefutott!")
    return all_summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mélytanulási modellek tanítása.")
    parser.add_argument("--resume", action="store_true", help="Már betanított modellek átugrása")
    args = parser.parse_args()
    run_all_training_experiments(skip_existing=args.resume)
