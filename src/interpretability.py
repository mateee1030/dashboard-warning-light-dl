"""10. lépés: Interpretálhatóság (Grad-CAM hőtérképek és t-SNE / PCA jellemzőtér-vizualizáció).

A Grad-CAM (Gradient-weighted Class Activation Mapping) megmutatja, hogy a konvolúciós
hálózat a műszerfal-kép mely régióira figyelt a döntés meghozatalakor: valóban az ikon
kritikus geometriai jellemzőire (pl. felkiáltójel, ABS felirat, hullámos vonalak,
olajcsepp) fókuszál-e, vagy a háttérzajra / tükröződésre?
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.dataset_torch import create_dataloaders, get_transforms
from src.models import build_model, extract_penultimate_features, get_target_gradcam_layer
from src.utils import configure_cpu_threads, configure_plot_style, get_device, load_json


class GradCAM:
    """Saját, tiszta PyTorch Grad-CAM implementáció forward/backward hook-okkal."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out) -> None:
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
        """Kiszámítja a normalizált [0..1] Grad-CAM hőtérképet egy képre (1, C, H, W)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        conf = float(probs[0, class_idx].item())

        score = logits[0, class_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        # Csatornánkénti globális átlagolt gradiens-súlyok (alpha_k)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = cv2.resize(cam_np, (input_tensor.shape[-1], input_tensor.shape[-2]))
        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, class_idx, conf

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def overlay_gradcam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Rávetíti a JET színtérképű Grad-CAM hőtérképet az eredeti RGB képre."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heatmap.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _load_best_model(device: torch.device) -> Tuple[nn.Module, str, str]:
    eval_report = load_json(METRICS_DIR / "test_evaluation_report.json")
    best_run = str(eval_report["selected_best_model_by_validation"])
    ckpt = torch.load(MODELS_DIR / f"{best_run}.pt", map_location="cpu", weights_only=False)
    model_key = ckpt["model_key"]
    dropout_p = ckpt["config"].get("dropout_p", 0.3)
    model = build_model(model_key, dropout_p=dropout_p)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    return model, best_run, model_key


def generate_gradcam_visualizations(
    model: nn.Module,
    run_name: str,
    model_key: str,
    device: torch.device,
) -> None:
    """Grad-CAM vizualizáció készítése helyes és téves/nehéz tesztmintákon."""
    configure_plot_style()
    pred_csv = METRICS_DIR / f"test_predictions_{run_name}.csv"
    df = pd.read_csv(pred_csv)
    _, eval_tf = get_transforms(img_size=IMG_SIZE, augment=False)

    # 8 eltérő osztályú helyes minta + 4 téves (vagy legbizonytalanabb) minta
    correct_picks = df[df["correct"]].drop_duplicates(subset=["label"]).head(8)
    wrong_df = df[~df["correct"]].sort_values("confidence", ascending=False)
    if len(wrong_df) >= 4:
        hard_picks = wrong_df.head(4)
    else:
        extra = df[df["correct"]].sort_values("confidence", ascending=True).head(4 - len(wrong_df))
        hard_picks = pd.concat([wrong_df, extra], ignore_index=True)

    target_layer = get_target_gradcam_layer(model, model_key)
    gradcam = GradCAM(model, target_layer)

    try:
        # 1. Ábra: Helyes osztályozások Grad-CAM hőtérképei (eredeti + overlay párban)
        fig, axes = plt.subplots(4, 4, figsize=(11.5, 10.5))
        for idx in range(len(correct_picks)):
            row = correct_picks.iloc[idx]
            img_path = PROCESSED_DATA_DIR / str(row["clean_filepath"])
            with Image.open(img_path) as im:
                rgb_pil = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            rgb_np = np.asarray(rgb_pil, dtype=np.uint8)
            inp = eval_tf(rgb_pil).unsqueeze(0).to(device)

            cam, pred_idx, conf = gradcam.generate(inp)
            blended = overlay_gradcam(rgb_np, cam, alpha=0.45)

            r = idx // 2
            c = (idx % 2) * 2
            axes[r, c].imshow(rgb_np)
            axes[r, c].set_title(f"Eredeti: {row['label']}", fontsize=8.5)
            axes[r, c].axis("off")

            axes[r, c + 1].imshow(blended)
            axes[r, c + 1].set_title(f"Grad-CAM -> {CLASS_NAMES[pred_idx]} ({conf:.2f})", fontsize=8.5, color="#1a7f37")
            axes[r, c + 1].axis("off")

        fig.suptitle(f"Grad-CAM magyarázhatóság: helyes predikciók ({run_name})", fontsize=12.5, y=0.995)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "13_gradcam_correct_examples.png", bbox_inches="tight")
        plt.close(fig)

        # 2. Ábra: Hibás / legbizonytalanabb esetek Grad-CAM elemzése
        fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.8))
        for idx in range(min(4, len(hard_picks))):
            row = hard_picks.iloc[idx]
            img_path = PROCESSED_DATA_DIR / str(row["clean_filepath"])
            with Image.open(img_path) as im:
                rgb_pil = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            rgb_np = np.asarray(rgb_pil, dtype=np.uint8)
            inp = eval_tf(rgb_pil).unsqueeze(0).to(device)

            cam, pred_idx, conf = gradcam.generate(inp)
            blended = overlay_gradcam(rgb_np, cam, alpha=0.48)

            r = idx // 2
            c = (idx % 2) * 2
            is_ok = bool(row["correct"])
            col_txt = "#1a7f37" if is_ok else "#cf222e"
            axes[r, c].imshow(rgb_np)
            axes[r, c].set_title(f"Valódi: {row['label']}\nblur={row['blur_sigma']} | glare={row['glare_level']}", fontsize=8)
            axes[r, c].axis("off")

            axes[r, c + 1].imshow(blended)
            axes[r, c + 1].set_title(f"Grad-CAM -> {CLASS_NAMES[pred_idx]} ({conf:.2f})", fontsize=8, color=col_txt)
            axes[r, c + 1].axis("off")

        fig.suptitle(f"Grad-CAM hibaelemzés: téves vagy bizonytalan esetek ({run_name})", fontsize=12, y=1.01)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "14_gradcam_hard_examples.png", bbox_inches="tight")
        plt.close(fig)
    finally:
        gradcam.close()


def generate_embedding_visualization(
    model: nn.Module,
    run_name: str,
    model_key: str,
    device: torch.device,
) -> None:
    """Az utolsó rejtett réteg (embedding) jellemzőterének 2D t-SNE vetülete a teszthalmazon."""
    configure_plot_style()
    _, _, test_loader = create_dataloaders(batch_size=32, img_size=IMG_SIZE, augment=False)

    feats_list = []
    labels_list = []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            emb = extract_penultimate_features(model, model_key, images)
            feats_list.append(emb.cpu().numpy())
            labels_list.append(labels.numpy())

    X_emb = np.vstack(feats_list)
    y_true = np.concatenate(labels_list)

    # PCA előszűrés (stabilabb t-SNE), majd 2D t-SNE
    n_pca = min(32, X_emb.shape[1], X_emb.shape[0] - 1)
    X_pca = PCA(n_components=n_pca, random_state=RANDOM_SEED).fit_transform(X_emb)
    perplexity = min(30, max(5, len(X_emb) // 20))
    X_2d = TSNE(n_components=2, perplexity=perplexity, random_state=RANDOM_SEED, init="pca").fit_transform(X_pca)

    fig, ax = plt.subplots(figsize=(10.5, 7.8))
    cmap = plt.get_cmap("tab20")
    for idx, cls_name in enumerate(CLASS_NAMES):
        mask = y_true == idx
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=28,
            alpha=0.82,
            color=cmap(idx),
            label=cls_name,
            edgecolors="white",
            linewidth=0.3,
        )
    ax.set_title(f"Teszthalmaz jellemzőtér-vizualizáció (t-SNE az utolsó konvolúciós embeddingből – {run_name})")
    ax.set_xlabel("t-SNE 1. komponens")
    ax.set_ylabel("t-SNE 2. komponens")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "15_embedding_tsne.png", bbox_inches="tight")
    plt.close(fig)


def run_interpretability() -> None:
    """Lefuttatja a Grad-CAM és t-SNE interpretálhatósági vizsgálatokat."""
    ensure_directories()
    configure_cpu_threads()
    device = get_device()
    model, run_name, model_key = _load_best_model(device)

    print(f"[Interpretability] Grad-CAM és t-SNE generálása a(z) {run_name} modellhez...")
    generate_gradcam_visualizations(model, run_name, model_key, device)
    generate_embedding_visualization(model, run_name, model_key, device)
    print("[Interpretability] Kész! Ábrák mentve a reports/figures/ mappába.")


if __name__ == "__main__":
    run_interpretability()
