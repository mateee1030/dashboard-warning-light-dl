"""Teljes end-to-end reprodukálható pipeline futtató script.

Futtatás:
    python run_all.py

Lépések:
    1. Nyers adathalmaz létrehozása (+ opcionális data/external fotók beolvasása)
    2. Adattisztítás, duplikáció/outlier szűrés és EDA ábrák
    3. Csoport-tudatos, adatszivárgás-mentes Train / Val / Test felosztás
    4. Klasszikus baseline modell (HOG + HSV + Logistic Regression) tanítása
    5. Mélytanulási modellek (Saját CNN, ResNet18 Frozen & Fine-Tuned, MobileNetV3-Small)
       és hiperparaméter/ablációs vizsgálatok tanítása
    6. Független teszthalmaz kiértékelés és hibaelemzés
    7. Grad-CAM és t-SNE interpretálhatósági vizualizációk generálása
"""

import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.baseline_model import train_baseline_model
from src.data_cleaning import run_data_cleaning
from src.data_split import create_leak_free_splits
from src.dataset_generator import build_raw_dataset
from src.evaluate import run_test_evaluation
from src.interpretability import run_interpretability
from src.train import run_all_training_experiments


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("MŰSZERFALON FELVILLANÓ JELZÉSEK AZONOSÍTÁSA – TELJES PIPELINE")
    print("=" * 72)

    print("\n[1/7] Nyers adathalmaz generálása...")
    build_raw_dataset()

    print("\n[2/7] Adattisztítás és feltáró elemzés (EDA)...")
    run_data_cleaning()

    print("\n[3/7] Adatszivárgás-mentes Train / Validation / Test felosztás...")
    create_leak_free_splits()

    print("\n[4/7] Klasszikus ML baseline modell tanítása...")
    train_baseline_model()

    print("\n[5/7] Mélytanulási modellek és hiperparaméter-kísérletek tanítása...")
    run_all_training_experiments()

    print("\n[6/7] Független teszthalmaz kiértékelése és hibaelemzés...")
    run_test_evaluation()

    print("\n[7/7] Interpretálhatóság (Grad-CAM + t-SNE embedding)...")
    run_interpretability()

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"TELJES PIPELINE SIKERESEN LEFUTOTT! Összidő: {elapsed/60:.1f} perc ({elapsed:.0f}s)")
    print("Eredmények: reports/metrics/ | Ábrák: reports/figures/ | Modellek: models/")
    print("=" * 72)


if __name__ == "__main__":
    main()
