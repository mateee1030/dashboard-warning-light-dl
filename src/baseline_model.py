"""5. lépés: Klasszikus gépi tanulási baseline modell (HOG + HSV színhisztogram + Logistic Regression).

Miért szükséges baseline modell?
Mielőtt mély neurális hálózatokat tanítanánk, egy egyszerű, gyors, kézzel tervezett
jellemzőkre épülő klasszikus modellt építünk. Ez megadja az alsó teljesítmény-referenciát,
amelyhez objektíven mérhető a konvolúciós hálózatok és a transfer learning hozzáadott értéke.
"""

import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASS_TO_IDX,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.utils import save_json


def extract_handcrafted_features(img_path: Path) -> np.ndarray:
    """HOG (Sobel-gradiens irányhisztogram) + HSV színhisztogram kinyerése."""
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    resized = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)

    # 1. HOG (Histogram of Oriented Gradients): 8x8 cellarács x 9 iránysáv (0..180 fok)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)

    n_cells = 8
    cell_sz = 64 // n_cells
    n_bins = 9
    hog_cells = np.zeros((n_cells, n_cells, n_bins), dtype=np.float32)
    bin_idx = np.clip((ang / 180.0 * n_bins).astype(np.int32), 0, n_bins - 1)
    for r in range(n_cells):
        for c in range(n_cells):
            m_cell = mag[r * cell_sz : (r + 1) * cell_sz, c * cell_sz : (c + 1) * cell_sz]
            b_cell = bin_idx[r * cell_sz : (r + 1) * cell_sz, c * cell_sz : (c + 1) * cell_sz]
            hist = np.bincount(b_cell.ravel(), weights=m_cell.ravel(), minlength=n_bins)
            hog_cells[r, c] = hist / (np.linalg.norm(hist) + 1e-6)
    hog_feat = hog_cells.flatten()

    # 2. HSV színhisztogram (a piros / sárga / kék / zöld LED-színek elkülönítésére)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    color_feat = np.concatenate([hist_h, hist_s, hist_v])
    color_feat = color_feat / (color_feat.sum() + 1e-6)

    return np.concatenate([hog_feat, color_feat]).astype(np.float32)


def _load_split_features(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    X = np.vstack([extract_handcrafted_features(PROCESSED_DATA_DIR / str(p)) for p in df["clean_filepath"]])
    y = np.array([CLASS_TO_IDX[str(lbl)] for lbl in df["label"]], dtype=np.int64)
    return X, y


def train_baseline_model() -> Dict[str, object]:
    """Betanítja a HOG + HSV + LogisticRegression baseline modellt.

    A StandardScaler illesztése szigorúan csak a train halmazon történik (Pipeline-ban),
    így garantáltan nincs adatszivárgás!
    """
    ensure_directories()
    t0 = time.perf_counter()

    print("[Baseline] Kézi jellemzők (HOG + HSV) kinyerése a train és val halmazokra...")
    X_train, y_train = _load_split_features(PROCESSED_DATA_DIR / "train.csv")
    X_val, y_val = _load_split_features(PROCESSED_DATA_DIR / "val.csv")

    # Hiperparaméter (C) választás kizárólag a validációs halmazon!
    best_c = 1.0
    best_val_f1 = -1.0
    best_pipe = None
    val_tuning_log = []

    for c_val in [0.05, 0.25, 1.0, 4.0]:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        max_iter=600,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        val_tuning_log.append({"C": c_val, "val_acc": round(val_acc, 4), "val_f1_macro": round(val_f1, 4)})
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val
            best_pipe = pipe

    assert best_pipe is not None
    train_pred = best_pipe.predict(X_train)
    val_pred = best_pipe.predict(X_val)
    elapsed = time.perf_counter() - t0

    model_path = MODELS_DIR / "baseline_hog_logreg.joblib"
    joblib.dump(best_pipe, model_path)

    summary = {
        "model_name": "Baseline (HOG + HSV + LogisticRegression)",
        "feature_dim": int(X_train.shape[1]),
        "best_C": best_c,
        "train_acc": round(float(accuracy_score(y_train, train_pred)), 4),
        "train_f1_macro": round(float(f1_score(y_train, train_pred, average="macro")), 4),
        "val_acc": round(float(accuracy_score(y_val, val_pred)), 4),
        "val_f1_macro": round(float(f1_score(y_val, val_pred, average="macro")), 4),
        "val_precision_macro": round(float(precision_score(y_val, val_pred, average="macro", zero_division=0)), 4),
        "val_recall_macro": round(float(recall_score(y_val, val_pred, average="macro", zero_division=0)), 4),
        "val_tuning_log": val_tuning_log,
        "training_time_sec": round(elapsed, 2),
        "model_path": str(model_path),
    }
    save_json(summary, METRICS_DIR / "baseline_train_summary.json")
    print(
        f"[Baseline] Kész ({elapsed:.1f}s)! Legjobb C={best_c} | "
        f"Train Acc={summary['train_acc']:.4f}, Val Acc={summary['val_acc']:.4f}, "
        f"Val Macro-F1={summary['val_f1_macro']:.4f}"
    )
    return summary


if __name__ == "__main__":
    train_baseline_model()
