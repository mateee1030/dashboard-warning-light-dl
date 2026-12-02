"""8. és 9. lépés: Független teszthalmaz-kiértékelés és mély hibaelemzés.

Mérőszámok:
- Accuracy, Macro/Weighted Precision, Recall, F1-score, Multi-class ROC-AUC (OvR)
- Konfúziós mátrix (abszolút és normalizált)
- Inferencia-idő (ms/kép) és modellméret (MB) – beágyazott/mobil szempont
- Hibaelemzés:
  1. Leggyakrabban összetévesztett osztálypárok
  2. Alcsoport-szintű pontosság: fényerő (dark / normal / bright_glare),
     elmosódottság (sharp / mild_blur / high_blur), kitakarás (occluded), OEM stílus
  3. A legnehezebb / tévesen osztályozott tesztképek vizuális galériája konfidenciával
"""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.baseline_model import extract_handcrafted_features
from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    FIGURES_DIR,
    IMG_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    ensure_directories,
)
from src.dataset_torch import create_dataloaders
from src.models import build_model
from src.utils import configure_cpu_threads, configure_plot_style, get_device, save_json


def _evaluate_baseline_on_test(test_df: pd.DataFrame) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    model_path = MODELS_DIR / "baseline_hog_logreg.joblib"
    pipe = joblib.load(model_path)

    t0 = time.perf_counter()
    X_test = np.vstack([extract_handcrafted_features(PROCESSED_DATA_DIR / str(p)) for p in test_df["clean_filepath"]])
    probs = pipe.predict_proba(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(test_df)

    y_true = np.array([CLASS_TO_IDX[str(lbl)] for lbl in test_df["label"]], dtype=np.int64)
    y_pred = probs.argmax(axis=1)
    size_mb = model_path.stat().st_size / (1024 * 1024)

    metrics = _compute_metrics_dict(
        run_name="baseline_hog_logreg",
        display_name="Baseline (HOG+HSV+LogReg)",
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        latency_ms=elapsed_ms,
        model_size_mb=size_mb,
        total_params=int(X_test.shape[1] * NUM_CLASSES),
    )
    return metrics, y_pred, probs


def _evaluate_torch_model_on_test(
    run_name: str,
    display_name: str,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    ckpt_path = MODELS_DIR / f"{run_name}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_key = ckpt["model_key"]
    dropout_p = ckpt["config"].get("dropout_p", 0.3)

    model = build_model(model_key, dropout_p=dropout_p)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    all_probs = []
    all_targets = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(labels.numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(test_loader.dataset)

    probs_arr = np.vstack(all_probs)
    y_true = np.concatenate(all_targets)
    y_pred = probs_arr.argmax(axis=1)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    metrics = _compute_metrics_dict(
        run_name=run_name,
        display_name=display_name,
        y_true=y_true,
        y_pred=y_pred,
        probs=probs_arr,
        latency_ms=elapsed_ms,
        model_size_mb=size_mb,
        total_params=int(ckpt["param_info"]["total_params"]),
    )
    return metrics, y_pred, probs_arr


def _compute_metrics_dict(
    run_name: str,
    display_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    latency_ms: float,
    model_size_mb: float,
    total_params: int,
) -> Dict[str, object]:
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    roc_auc_macro = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    return {
        "run_name": run_name,
        "display_name": display_name,
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "test_f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "test_f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "test_roc_auc_ovr_macro": round(roc_auc_macro, 4),
        "inference_ms_per_image": round(latency_ms, 2),
        "model_size_mb": round(model_size_mb, 2),
        "total_params": total_params,
        "per_class_report": {
            cls: {
                "precision": round(report_dict[cls]["precision"], 4),
                "recall": round(report_dict[cls]["recall"], 4),
                "f1": round(report_dict[cls]["f1-score"], 4),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
    }


def _plot_model_comparison(metrics_list: List[Dict[str, object]]) -> None:
    configure_plot_style()
    names = [str(m["display_name"]) for m in metrics_list]
    accs = [float(m["test_accuracy"]) for m in metrics_list]
    f1s = [float(m["test_f1_macro"]) for m in metrics_list]
    latencies = [float(m["inference_ms_per_image"]) for m in metrics_list]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(names))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, accs, width=w, label="Test Accuracy", color="#4C78A8")
    b2 = axes[0].bar(x + w / 2, f1s, width=w, label="Test Macro-F1", color="#54A24B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.0, 1.12)
    axes[0].set_ylabel("Érték (0–1)")
    axes[0].set_title("Modellek összehasonlítása a független teszthalmazon")
    axes[0].legend()
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)

    b3 = axes[1].bar(x, latencies, color="#F58518", edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Inferencia-idő (ms / kép)")
    axes[1].set_title("Inferencia sebesség összehasonlítása (GPU/CPU)")
    for bar, v in zip(b3, latencies):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(latencies) * 0.02, f"{v:.2f} ms", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(latencies) * 1.18)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "08_model_comparison_test.png", bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_title: str, filename: str) -> None:
    configure_plot_style()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Sor-normalizált arány (Recall)"},
        ax=ax,
    )
    ax.set_xlabel("Prediktált osztály")
    ax.set_ylabel("Valódi osztály")
    ax.set_title(f"Konfúziós mátrix (darabszám + normalizált szín) – {model_title}")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def _plot_multiclass_roc(y_true: np.ndarray, probs: np.ndarray, model_title: str) -> None:
    configure_plot_style()
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    cmap = plt.get_cmap("tab20")

    for i, cls_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc_i = roc_auc_score(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, color=cmap(i), lw=1.6, label=f"{cls_name} (AUC={auc_i:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Véletlen tipp (AUC=0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title(f"Multi-class ROC görbék (One-vs-Rest) – {model_title}")
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "10_roc_curves_best_model.png", bbox_inches="tight")
    plt.close(fig)


def _run_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    best_model_name: str,
) -> Dict[str, object]:
    """9. lépés: Mély hibaelemzés alcsoportok, tévesztési párok és konkrét hibás képek szerint."""
    configure_plot_style()
    df = test_df.copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df["pred_label"] = [CLASS_NAMES[i] for i in y_pred]
    df["correct"] = (y_true == y_pred)
    df["confidence"] = probs.max(axis=1)
    df["true_class_prob"] = probs[np.arange(len(y_true)), y_true]

    errors_df = df[~df["correct"]].sort_values(by="confidence", ascending=False)

    # 1. Leggyakoribb összetévesztett párok
    confused_pairs = (
        errors_df.groupby(["label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    # 2. Alcsoport-szintű pontosság (fényerő, elmosódottság, kitakarás, OEM stílus)
    subgroup_reports: Dict[str, Dict[str, Dict[str, object]]] = {}
    for col in ["brightness_group", "blur_group", "occluded", "cluster_type", "style_id"]:
        grp_stats = {}
        for val, sub in df.groupby(col):
            grp_stats[str(val)] = {
                "count": int(len(sub)),
                "accuracy": round(float(sub["correct"].mean()), 4),
                "error_count": int((~sub["correct"]).sum()),
            }
        subgroup_reports[col] = grp_stats

    # Ábra 1: Alcsoport-szintű pontosság
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (col, title) in zip(
        axes,
        [
            ("brightness_group", "Pontosság fényerő/tükröződés szerint"),
            ("blur_group", "Pontosság elmosódás (blur) szerint"),
            ("occluded", "Pontosság részleges kitakarás szerint"),
        ],
    ):
        stats = subgroup_reports[col]
        keys = list(stats.keys())
        vals = [stats[k]["accuracy"] for k in keys]
        cnts = [stats[k]["count"] for k in keys]
        bars = ax.bar(keys, vals, color="#4C78A8", edgecolor="black", linewidth=0.5)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Test Accuracy")
        for bar, v, n in zip(bars, vals, cnts):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}\n(n={n})", ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "11_error_analysis_subgroups.png", bbox_inches="tight")
    plt.close(fig)

    # Ábra 2: Legmagasabb konfidenciájú tévesztések (vagy legbizonytalanabb minták, ha kevés a hiba)
    if len(errors_df) >= 8:
        show_df = errors_df.head(12)
        gallery_title = f"Hibaelemzés: Tévesen osztályozott tesztképek ({best_model_name})"
    else:
        # Összes hiba + legalacsonyabb konfidenciájú helyes predikciók kiegészítésként
        hard_correct = df[df["correct"]].sort_values(by="confidence", ascending=True).head(max(0, 12 - len(errors_df)))
        show_df = pd.concat([errors_df, hard_correct], ignore_index=True).head(12)
        gallery_title = f"Hibaelemzés: Tévesztések és legbizonytalanabb tesztképek ({best_model_name})"

    n_show = len(show_df)
    cols = 4
    rows = max(1, int(np.ceil(n_show / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.9 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        if idx < n_show:
            row = show_df.iloc[idx]
            im = Image.open(PROCESSED_DATA_DIR / str(row["clean_filepath"]))
            ax.imshow(im)
            is_ok = bool(row["correct"])
            title_col = "#1a7f37" if is_ok else "#cf222e"
            status_txt = "HELYES (bizonytalan)" if is_ok else "HIBA"
            ax.set_title(
                f"{status_txt}\nValódi: {row['label']}\nPred: {row['pred_label']} ({row['confidence']:.2f})\n"
                f"blur={row['blur_sigma']} | glare={row['glare_level']}",
                fontsize=7.5,
                color=title_col,
            )
        ax.axis("off")

    fig.suptitle(gallery_title, fontsize=12, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "12_error_gallery.png", bbox_inches="tight")
    plt.close(fig)

    # Részletes teszt predikciók mentése (későbbi Grad-CAM hibaelemzéshez is)
    df.to_csv(METRICS_DIR / f"test_predictions_{best_model_name}.csv", index=False, encoding="utf-8")

    error_summary = {
        "best_model": best_model_name,
        "total_test_samples": int(len(df)),
        "total_errors": int(len(errors_df)),
        "error_rate": round(float(len(errors_df) / len(df)), 4),
        "top_confused_pairs": confused_pairs.head(10).to_dict(orient="records"),
        "subgroup_performance": subgroup_reports,
        "mean_confidence_correct": round(float(df[df["correct"]]["confidence"].mean()), 4),
        "mean_confidence_errors": round(float(errors_df["confidence"].mean()), 4) if len(errors_df) > 0 else None,
    }
    save_json(error_summary, METRICS_DIR / "error_analysis_report.json")
    return error_summary


def run_test_evaluation() -> Dict[str, object]:
    """Kiértékeli az összes betanított modellt a független teszthalmazon."""
    ensure_directories()
    configure_cpu_threads()
    device = get_device()

    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    _, _, test_loader = create_dataloaders(batch_size=32, img_size=IMG_SIZE, augment=False)

    print(f"[Evaluate] Független teszthalmaz kiértékelése ({len(test_df)} kép)...")
    all_metrics: List[Dict[str, object]] = []
    preds_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 1. Baseline modell
    base_metrics, base_pred, base_probs = _evaluate_baseline_on_test(test_df)
    all_metrics.append(base_metrics)
    preds_map["baseline_hog_logreg"] = (base_pred, base_probs)

    # 2. Mélytanulási modellek
    dl_models = [
        ("custom_cnn", "Saját CNN (DashboardCNN)"),
        ("resnet18_frozen", "ResNet18 (Feature Extraction)"),
        ("resnet18_finetuned", "ResNet18 (Fine-Tuned)"),
        ("mobilenet_v3_small", "MobileNetV3-Small (Fine-Tuned)"),
    ]
    for run_name, display_name in dl_models:
        m, pred, probs = _evaluate_torch_model_on_test(run_name, display_name, test_loader, device)
        all_metrics.append(m)
        preds_map[run_name] = (pred, probs)

    # Legjobb mélytanulási modell kiválasztása a validációs összefoglaló alapján (NE a teszthalmaz alapján!)
    from src.utils import load_json
    train_summary = load_json(METRICS_DIR / "training_summary.json")
    best_val_entry = max(train_summary["main_models"], key=lambda r: r["best_val_f1_macro"])
    best_run_name = str(best_val_entry["run_name"])
    best_display = next(m["display_name"] for m in all_metrics if m["run_name"] == best_run_name)

    y_true = np.array([CLASS_TO_IDX[str(lbl)] for lbl in test_df["label"]], dtype=np.int64)
    best_pred, best_probs = preds_map[best_run_name]

    # Összehasonlító ábrák
    _plot_model_comparison(all_metrics)
    _plot_confusion_matrix(y_true, best_pred, str(best_display), "09_confusion_matrix_best_model.png")
    _plot_confusion_matrix(
        y_true,
        preds_map["baseline_hog_logreg"][0],
        "Baseline (HOG+HSV+LogReg)",
        "09b_confusion_matrix_baseline.png",
    )
    _plot_multiclass_roc(y_true, best_probs, str(best_display))

    # Hibaelemzés a legjobb modellen
    error_summary = _run_error_analysis(test_df, y_true, best_pred, best_probs, best_run_name)

    # Eredménytábla mentése CSV és JSON formátumban
    summary_rows = [
        {
            k: m[k]
            for k in [
                "run_name",
                "display_name",
                "test_accuracy",
                "test_precision_macro",
                "test_recall_macro",
                "test_f1_macro",
                "test_roc_auc_ovr_macro",
                "inference_ms_per_image",
                "model_size_mb",
                "total_params",
            ]
        }
        for m in all_metrics
    ]
    pd.DataFrame(summary_rows).to_csv(METRICS_DIR / "test_comparison_table.csv", index=False, encoding="utf-8")

    full_report = {
        "selected_best_model_by_validation": best_run_name,
        "models": all_metrics,
        "error_analysis": error_summary,
    }
    save_json(full_report, METRICS_DIR / "test_evaluation_report.json")

    print("\n[Evaluate] Független teszthalmaz összefoglaló:")
    for r in summary_rows:
        print(
            f"  - {r['display_name']:32s} | Acc={r['test_accuracy']:.4f} | "
            f"Macro-F1={r['test_f1_macro']:.4f} | ROC-AUC={r['test_roc_auc_ovr_macro']:.4f} | "
            f"{r['inference_ms_per_image']:.2f} ms/kép"
        )
    print(f"  Validáció alapján kiválasztott fő modell: {best_run_name} ({best_display})")
    return full_report


if __name__ == "__main__":
    run_test_evaluation()
