"""Generálja a Google Colabon és helyi Jupyterben is futtatható notebookot (`notebooks/teljes_projekt.ipynb`)."""

from pathlib import Path

import nbformat as nbf

from src.config import PROJECT_ROOT


def build_project_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Műszerfalon felvillanó jelzések azonosítása mélytanulással

Ez a Jupyter / Google Colab notebook végigvezet a teljes gépi tanulási és mélytanulási munkafolyamaton:
1. **Problémaválasztás és 14 ISO 2575 osztály definiálása**
2. **Saját adatkészlet felépítése** (realisztikus műszerfal-generátor + saját/külső fotók integrációja)
3. **Adattisztítás és feltáró elemzés (EDA)** (sérült fájlok, MD5 és dHash duplikációk, outlierek kiszűrése)
4. **Csoport-tudatos (adatszivárgás-mentes) Train / Validation / Test felosztás**
5. **Klasszikus ML baseline modell** (HOG + HSV színhisztogram + Logistic Regression)
6. **Mélytanulási modellek és Transfer Learning** (`DashboardCNN`, `ResNet18 Frozen`, `ResNet18 Fine-Tuned`, `MobileNetV3-Small`) + hiperparaméter/ablációs vizsgálat
7. **Független teszthalmaz kiértékelés és hibaelemzés** (Accuracy, Precision, Recall, Macro-F1, ROC-AUC, konfúziós mátrix, alcsoport-elemzés)
8. **Interpretálhatóság és felelősségteljes MI** (Grad-CAM hőtérképek, t-SNE jellemzőtér)
9. **Gyakorlati predikció egyetlen képre** (súlyosság + magyar nyelvű sofőrtanács)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Környezet ellenőrzése (Google Colabon szükség esetén: !pip install -r requirements.txt)
import sys
from pathlib import Path
import torch

# Ha a notebooks/ mappából futtatod, lépjünk fel a projekt gyökerébe
if Path.cwd().name == "notebooks":
    import os
    os.chdir("..")
sys.path.insert(0, str(Path.cwd()))

print("Munkakönyvtár:", Path.cwd())
print("PyTorch verzió:", torch.__version__)
print("Elérhető eszköz:", "CUDA GPU" if torch.cuda.is_available() else "CPU")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1–2. Osztályok áttekintése és nyers adathalmaz létrehozása
A projekt 14 szabványos (ISO 2575) visszajelző ikont kezel 3 súlyossági kategóriában (Kritikus piros, Figyelmeztető sárga, Tájékoztató kék/zöld). Ha saját műszerfal-fotókat teszel a `data/external/<osztaly>/` mappába, a generátor azokat is automatikusan beolvassa."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import pandas as pd
from src.config import DASHBOARD_CLASSES
from src.dataset_generator import build_raw_dataset

pd.DataFrame([
    {"osztaly": k, "magyar_nev": v["hu_name"], "sulyossag": v["severity"]}
    for k, v in DASHBOARD_CLASSES.items()
])
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Nyers adathalmaz létrehozása (ha már létezik, újragenerálja reprodukáhatóan)
raw_df = build_raw_dataset(samples_per_class=245, num_sessions_per_class=35)
raw_df.head()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Adattisztítás és feltáró adatelemzés (EDA)
A tisztítás kiszűri a sérült képeket, túl kicsi felbontású fájlokat, pontos (MD5) és közel-duplikációkat (perceptuális dHash), valamint a kiégett / teljesen sötét outliereket."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from IPython.display import Image, display
from src.data_cleaning import run_data_cleaning

clean_df, cleaning_report = run_data_cleaning()
print(cleaning_report["cleaning_stats"])

display(Image("reports/figures/01_cleaning_summary.png"))
display(Image("reports/figures/02_class_distribution.png"))
display(Image("reports/figures/03_dataset_samples.png"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Csoport-tudatos Train / Validation / Test felosztás
A felosztás `vehicle_session_id` (jármű/fotózási munkamenet) szerint történik, így azonos jármű képei nem kerülhetnek egyszerre a tanító és a teszt halmazba (nincs adatszivárgás)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.data_split import create_leak_free_splits

train_df, val_df, test_df = create_leak_free_splits()
display(Image("reports/figures/05_split_distribution.png"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Klasszikus ML Baseline (HOG + HSV + Logistic Regression)
A `StandardScaler` illesztése kizárólag a `train` halmazon történik, a regularizációs paraméter (`C`) választása pedig kizárólag a `validation` halmazon."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.baseline_model import train_baseline_model

baseline_summary = train_baseline_model()
baseline_summary
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6–7. Mélytanulási modellek tanítása, Transfer Learning és ablációs kísérletek
Négy fő mélytanulási modellt (`custom_cnn`, `resnet18_frozen`, `resnet18_finetuned`, `mobilenet_v3_small`) és két hiperparaméter-ablációt (`SGD vs AdamW`, `Augmentation+Dropout vs No Regularization`) hasonlítunk össze."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.train import run_all_training_experiments

train_summary = run_all_training_experiments()
display(Image("reports/figures/06_learning_curves_main_models.png"))
display(Image("reports/figures/07_learning_curves_ablation.png"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8–9. Független teszthalmaz kiértékelés és hibaelemzés
A teszthalmazt kizárólag a végleges kiértékeléshez használjuk. Megvizsgáljuk az osztályonkénti mérőszámokat, a konfúziós mátrixot, a multi-class ROC/AUC görbéket, valamint az elmosódás/tükröződés/kitakarás szerinti alcsoport-teljesítményt."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.evaluate import run_test_evaluation

eval_report = run_test_evaluation()
pd.read_csv("reports/metrics/test_comparison_table.csv")
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(Image("reports/figures/08_model_comparison_test.png"))
display(Image("reports/figures/09_confusion_matrix_best_model.png"))
display(Image("reports/figures/10_roc_curves_best_model.png"))
display(Image("reports/figures/11_error_analysis_subgroups.png"))
display(Image("reports/figures/12_error_gallery.png"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 10. Interpretálhatóság (Grad-CAM és t-SNE embedding vizualizáció)
A Grad-CAM hőtérképek igazolják, hogy a modell a piktogramok meghatározó részleteire fókuszál, a t-SNE pedig megmutatja az osztályok szeparáltságát az utolsó rejtett rétegben."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.interpretability import run_interpretability

run_interpretability()
display(Image("reports/figures/13_gradcam_correct_examples.png"))
display(Image("reports/figures/14_gradcam_hard_examples.png"))
display(Image("reports/figures/15_embedding_tsne.png"))
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 11. Interaktív kipróbálás egy tesztképen (predikció + sofőrtanács)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
from predict import predict_image

sample_rel = test_df.iloc[0]["clean_filepath"]
sample_path = Path("data/processed") / sample_rel
res = predict_image(sample_path, gradcam_out=Path("reports/figures/demo_prediction_gradcam.png"))
print("Valódi címke:", test_df.iloc[0]["label"])
print("Predikció:", res["best_prediction"])
display(Image("reports/figures/demo_prediction_gradcam.png"))
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    out_path = PROJECT_ROOT / "notebooks" / "teljes_projekt.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Notebook] Elkészült: {out_path}")
    return out_path


if __name__ == "__main__":
    build_project_notebook()
