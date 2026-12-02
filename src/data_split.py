"""4. lépés: Csoport-tudatos (Group-aware) Train / Validation / Test felosztás.

Miért nem egyszerű véletlen felosztást használunk?
Valós autós alkalmazásban ugyanarról a járműről/műszerfalról több fotó is készülhet
azonos fényviszonyokkal és OEM piktogram-stílussal (`vehicle_session_id`).
Ha ugyanazon jármű/munkamenet képei bekerülnének a train és a test halmazba is,
a modell a konkrét műszerfal hátterét memorizálná (csoportos adatszivárgás / data leakage),
és irreálisan magas teszt pontosságot mérnénk.

Ezért a felosztást a `vehicle_session_id` csoportok szintjén, osztályarány-tartóan
végezzük (~70% train / ~15% validation / ~15% test), majd automatikus ellenőrzésekkel
bizonyítjuk, hogy:
- nincs közös kép-útvonal,
- nincs közös MD5 hash,
- nincs közös `vehicle_session_id` a train, validation és test halmazok között.
"""

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.utils import configure_plot_style, save_json


def create_leak_free_splits(
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Csoport-tudatos (vehicle_session_id szerinti) 70/15/15 train/val/test felosztás."""
    ensure_directories()
    configure_plot_style()
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    clean_path = PROCESSED_DATA_DIR / "clean_metadata.csv"
    if not clean_path.exists():
        raise FileNotFoundError(f"Hiányzik a tisztított manifest: {clean_path}")

    df = pd.read_csv(clean_path)

    # Egyedi jármű-munkamenetek determinisztikus, stílus-kiegyensúlyozott szétosztása
    sessions = sorted(df["vehicle_session_id"].unique())
    rng = np.random.default_rng(seed)

    # Ha van elég munkamenet (pl. 24), pontosan arányosan osztjuk szét őket,
    # ügyelve arra, hogy minden OEM stílus reprezentálva legyen a trainben,
    # és a test/val is változatos stílusokat tartalmazzon.
    session_df = (
        df.groupby("vehicle_session_id")
        .agg(style_id=("style_id", "first"), count=("label", "count"))
        .reset_index()
    )

    train_sessions, val_sessions, test_sessions = [], [], []
    # Stílusonként szétosztva garantáljuk, hogy a val és test se essen egyetlen stílusra
    for _, grp in session_df.groupby("style_id"):
        grp_sessions = list(grp["vehicle_session_id"].values)
        rng.shuffle(grp_sessions)
        n = len(grp_sessions)
        if n >= 3:
            n_test = max(1, int(round(n * test_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            n_train = n - n_val - n_test
            if n_train < 1:
                n_train = 1
                n_val = max(0, n - n_train - n_test)
            test_sessions.extend(grp_sessions[:n_test])
            val_sessions.extend(grp_sessions[n_test : n_test + n_val])
            train_sessions.extend(grp_sessions[n_test + n_val :])
        else:
            # Nagyon kis csoport (pl. külső fotók) esetén arányos elosztás
            for idx, s in enumerate(grp_sessions):
                if idx % 5 == 0:
                    test_sessions.append(s)
                elif idx % 5 == 1:
                    val_sessions.append(s)
                else:
                    train_sessions.append(s)

    train_set = set(train_sessions)
    val_set = set(val_sessions)
    test_set = set(test_sessions)

    # Garantált diszjunktivitás ellenőrzése
    assert train_set.isdisjoint(val_set), "Adatszivárgás: train és val közös session!"
    assert train_set.isdisjoint(test_set), "Adatszivárgás: train és test közös session!"
    assert val_set.isdisjoint(test_set), "Adatszivárgás: val és test közös session!"

    df["split"] = df["vehicle_session_id"].map(
        lambda s: "train" if s in train_set else ("val" if s in val_set else "test")
    )

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Automatikus adatszivárgás-ellenőrzések (fájlútvonal + MD5 hash + csoport ID)
    for name_a, df_a, name_b, df_b in [
        ("train", train_df, "val", val_df),
        ("train", train_df, "test", test_df),
        ("val", val_df, "test", test_df),
    ]:
        shared_paths = set(df_a["clean_filepath"]).intersection(set(df_b["clean_filepath"]))
        shared_hashes = set(df_a["md5_hash"]).intersection(set(df_b["md5_hash"]))
        shared_sessions = set(df_a["vehicle_session_id"]).intersection(set(df_b["vehicle_session_id"]))
        assert len(shared_paths) == 0, f"Közös fájl {name_a} és {name_b} között!"
        assert len(shared_hashes) == 0, f"Közös MD5 hash {name_a} és {name_b} között!"
        assert len(shared_sessions) == 0, f"Közös session {name_a} és {name_b} között!"

    # Mentés CSV-kbe
    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(PROCESSED_DATA_DIR / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False, encoding="utf-8")

    total = len(df)
    split_report: Dict[str, object] = {
        "strategy": "Group-aware stratified split by vehicle_session_id (style-balanced)",
        "total_clean_samples": total,
        "splits": {
            "train": {
                "count": len(train_df),
                "ratio": round(len(train_df) / total, 4),
                "sessions": sorted(train_set),
                "num_sessions": len(train_set),
            },
            "val": {
                "count": len(val_df),
                "ratio": round(len(val_df) / total, 4),
                "sessions": sorted(val_set),
                "num_sessions": len(val_set),
            },
            "test": {
                "count": len(test_df),
                "ratio": round(len(test_df) / total, 4),
                "sessions": sorted(test_set),
                "num_sessions": len(test_set),
            },
        },
        "leakage_checks": {
            "shared_filepaths": 0,
            "shared_md5_hashes": 0,
            "shared_vehicle_sessions": 0,
            "status": "PASSED",
        },
    }
    save_json(split_report, METRICS_DIR / "split_report.json")
    _plot_split_distribution(train_df, val_df, test_df)

    print(
        f"[Data Split] Kész (adatszivárgás-ellenőrzés: PASSED)! "
        f"Train: {len(train_df)} ({len(train_df)/total:.1%}), "
        f"Val: {len(val_df)} ({len(val_df)/total:.1%}), "
        f"Test: {len(test_df)} ({len(test_df)/total:.1%})."
    )
    return train_df, val_df, test_df


def _plot_split_distribution(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    tr = train_df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    va = val_df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    te = test_df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)

    x = np.arange(len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(x, tr.values, label=f"Train ({len(train_df)})", color="#4C78A8")
    ax.bar(x, va.values, bottom=tr.values, label=f"Validation ({len(val_df)})", color="#F58518")
    ax.bar(x, te.values, bottom=tr.values + va.values, label=f"Test ({len(test_df)})", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Képek száma (db)")
    ax.set_title("Train / Validation / Test osztályeloszlás (csoport-tudatos felosztás)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_split_distribution.png")
    plt.close(fig)


if __name__ == "__main__":
    create_leak_free_splits()
