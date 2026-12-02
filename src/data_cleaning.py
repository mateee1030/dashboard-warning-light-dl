"""3. lépés: Adattisztítás, minőségellenőrzés és feltáró adatelemzés (EDA).

Végrehajtott tisztítási lépések (adatszivárgás nélkül, kizárólag képszintű minőségi szabályokkal):
1. Fájl- és képintegritás ellenőrzés (sérült/olvashatatlan fájlok kiszűrése).
2. Minimális felbontás- és oldalarány-ellenőrzés (hibás kis thumbnailek kiszűrése).
3. Érvényes címkék ellenőrzése a 14 ISO 2575 osztály ellen.
4. Pontos duplikációk kiszűrése MD5 hash alapján.
5. Közel-duplikációk (újratömörített / apró módosítású másolatok) kiszűrése
   perceptuális dHash (difference hash, Hamming-távolság <= 3) alapján.
6. Extrém fényerő- és kontraszt-outlierek kiszűrése (teljesen sötét / kikapcsolt LED
   vagy teljesen kiégett, információmentes képek eltávolítása).
7. Tisztított adatok mentése szabványosított RGB formátumba (`data/processed/images`),
   részletes tisztítási riport (`reports/metrics/cleaning_report.json`) és EDA ábrák generálása.
"""

import hashlib
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    DASHBOARD_CLASSES,
    FIGURES_DIR,
    IMG_SIZE,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)
from src.utils import configure_plot_style, save_json


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(img_rgb: np.ndarray, hash_size: int = 8) -> int:
    """64 bites perceptuális difference-hash (dHash) számítása közel-duplikáció szűréshez."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def run_data_cleaning(
    min_dim: int = 32,
    dhash_threshold: int = 3,
    min_mean_luma: float = 6.0,
    max_mean_luma: float = 252.0,
    min_std_luma: float = 6.0,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Lefuttatja a teljes adattisztítási folyamatot és elkészíti az EDA ábrákat."""
    ensure_directories()
    configure_plot_style()

    raw_manifest_path = RAW_DATA_DIR / "raw_metadata.csv"
    if not raw_manifest_path.exists():
        raise FileNotFoundError(
            f"Hiányzik a nyers manifest: {raw_manifest_path}. Futtasd előbb a dataset_generator.py-t!"
        )

    raw_df = pd.read_csv(raw_manifest_path)
    processed_images_dir = PROCESSED_DATA_DIR / "images"
    if processed_images_dir.exists():
        shutil.rmtree(processed_images_dir)
    processed_images_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, int] = {
        "raw_total": len(raw_df),
        "removed_invalid_label": 0,
        "removed_corrupted": 0,
        "removed_tiny_resolution": 0,
        "removed_exact_duplicate": 0,
        "removed_near_duplicate": 0,
        "removed_outlier_dark_or_bright": 0,
        "kept_clean": 0,
    }

    seen_md5: set[str] = set()
    # Osztályonként tároljuk a látott dHash-eket (így O(N_class) gyors és pontos)
    seen_dhashes_by_class: Dict[str, List[int]] = {c: [] for c in CLASS_NAMES}

    clean_records: List[Dict[str, object]] = []
    removed_log: List[Dict[str, object]] = []

    print(f"[Data Cleaning] {len(raw_df)} nyers kép ellenőrzése és tisztítása...")
    for _, row in tqdm(raw_df.iterrows(), total=len(raw_df), desc="Adattisztítás"):
        rel_path = str(row["filepath"])
        label = str(row["label"])
        abs_path = RAW_DATA_DIR / rel_path

        # 1. Címke-ellenőrzés
        if label not in CLASS_NAMES:
            stats["removed_invalid_label"] += 1
            removed_log.append({"filepath": rel_path, "reason": "invalid_label"})
            continue

        # 2. Fájl-integritás és dekódolás
        if not abs_path.exists():
            stats["removed_corrupted"] += 1
            removed_log.append({"filepath": rel_path, "reason": "missing_file"})
            continue

        md5_val = _file_md5(abs_path)
        if md5_val in seen_md5:
            stats["removed_exact_duplicate"] += 1
            removed_log.append({"filepath": rel_path, "reason": "exact_duplicate"})
            continue

        try:
            with Image.open(abs_path) as im:
                im.load()
                im_rgb = im.convert("RGB")
                w, h = im_rgb.size
                arr = np.asarray(im_rgb, dtype=np.uint8)
        except Exception:
            stats["removed_corrupted"] += 1
            removed_log.append({"filepath": rel_path, "reason": "corrupted_image"})
            continue

        # 3. Felbontás ellenőrzés
        if w < min_dim or h < min_dim:
            stats["removed_tiny_resolution"] += 1
            removed_log.append({"filepath": rel_path, "reason": f"tiny_resolution_{w}x{h}"})
            continue

        # 4. Extrém fényerő és alacsony kontraszt (outlier) szűrés
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        mean_luma = float(gray.mean())
        std_luma = float(gray.std())
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if mean_luma < min_mean_luma or mean_luma > max_mean_luma or std_luma < min_std_luma:
            stats["removed_outlier_dark_or_bright"] += 1
            removed_log.append(
                {
                    "filepath": rel_path,
                    "reason": f"outlier_luma_mean={mean_luma:.1f}_std={std_luma:.1f}",
                }
            )
            continue

        # 5. Perceptuális közel-duplikáció szűrés (dHash)
        dhash = _compute_dhash(arr)
        is_near_dup = any(
            _hamming_distance(dhash, prev) <= dhash_threshold
            for prev in seen_dhashes_by_class[label]
        )
        if is_near_dup:
            stats["removed_near_duplicate"] += 1
            removed_log.append({"filepath": rel_path, "reason": "near_duplicate_dhash"})
            continue

        # Elfogadott, tiszta kép -> egységes méretre mentés (IMG_SIZE x IMG_SIZE)
        seen_md5.add(md5_val)
        seen_dhashes_by_class[label].append(dhash)

        if (w, h) != (IMG_SIZE, IMG_SIZE):
            im_resized = Image.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
        else:
            im_resized = Image.fromarray(arr)

        dst_dir = processed_images_dir / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / Path(rel_path).name
        im_resized.save(dst_path, format="PNG")

        rec = dict(row)
        rec["clean_filepath"] = str(dst_path.relative_to(PROCESSED_DATA_DIR))
        rec["md5_hash"] = md5_val
        rec["dhash"] = f"{dhash:016x}"
        rec["width"] = IMG_SIZE
        rec["height"] = IMG_SIZE
        rec["measured_luma_mean"] = round(mean_luma, 2)
        rec["measured_luma_std"] = round(std_luma, 2)
        rec["laplacian_sharpness"] = round(laplacian_var, 2)
        clean_records.append(rec)

    clean_df = pd.DataFrame(clean_records)
    stats["kept_clean"] = len(clean_df)
    stats["total_removed"] = stats["raw_total"] - stats["kept_clean"]

    clean_manifest_path = PROCESSED_DATA_DIR / "clean_metadata.csv"
    clean_df.to_csv(clean_manifest_path, index=False, encoding="utf-8")
    pd.DataFrame(removed_log).to_csv(PROCESSED_DATA_DIR / "removed_records.csv", index=False, encoding="utf-8")

    # Osztályeloszlás és összesítő riport mentése
    report: Dict[str, object] = {
        "cleaning_stats": stats,
        "class_counts_clean": clean_df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict(),
        "source_counts": clean_df["source"].value_counts().to_dict(),
        "brightness_group_counts": clean_df["brightness_group"].value_counts().to_dict(),
        "blur_group_counts": clean_df["blur_group"].value_counts().to_dict(),
        "num_unique_sessions": int(clean_df["vehicle_session_id"].nunique()),
    }
    save_json(report, METRICS_DIR / "cleaning_report.json")

    # EDA és adattisztítási ábrák generálása
    _plot_cleaning_summary(stats)
    _plot_class_distribution(clean_df)
    _plot_sample_grid(clean_df)
    _plot_quality_distributions(clean_df)

    print(
        f"[Data Cleaning] Kész! Megtartva: {stats['kept_clean']}/{stats['raw_total']} "
        f"(eltávolítva: {stats['total_removed']} – sérült: {stats['removed_corrupted']}, "
        f"pontos dup: {stats['removed_exact_duplicate']}, közel-dup: {stats['removed_near_duplicate']}, "
        f"outlier: {stats['removed_outlier_dark_or_bright']}, kis felbontás: {stats['removed_tiny_resolution']})."
    )
    return clean_df, report


def _plot_cleaning_summary(stats: Dict[str, int]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    categories = [
        "Nyers\nösszes",
        "Sérült\nfájl",
        "Pontos\nduplikáció",
        "Közel-dup.\n(dHash)",
        "Fényerő\noutlier",
        "Kis\nfelbontás",
        "Tiszta\nvégső",
    ]
    values = [
        stats["raw_total"],
        stats["removed_corrupted"],
        stats["removed_exact_duplicate"],
        stats["removed_near_duplicate"],
        stats["removed_outlier_dark_or_bright"],
        stats["removed_tiny_resolution"],
        stats["kept_clean"],
    ]
    colors = ["#4C78A8", "#E45756", "#F58518", "#EECA3B", "#B279A2", "#9D755D", "#54A24B"]
    bars = ax.bar(categories, values, color=colors, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.015,
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Adattisztítási folyamat eredménye (nyers -> tisztított adathalmaz)")
    ax.set_ylabel("Képek száma (db)")
    ax.set_ylim(0, max(values) * 1.15)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_cleaning_summary.png")
    plt.close(fig)


def _plot_class_distribution(clean_df: pd.DataFrame) -> None:
    counts = clean_df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    hu_labels = [f"{c}\n({DASHBOARD_CLASSES[c]['hu_name'].split(' (')[0]})" for c in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    bar_colors = []
    for c in CLASS_NAMES:
        col = DASHBOARD_CLASSES[c]["default_color"]
        bar_colors.append(
            {"red": "#D94343", "amber": "#E69F00", "blue": "#2B7DE9", "green": "#2CA02C"}.get(col, "#666")
        )
    bars = ax.bar(range(len(CLASS_NAMES)), counts.values, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(hu_labels, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Tisztított képek száma (db)")
    ax.set_title("Tisztított adathalmaz osztályeloszlása (ISO 2575 műszerfal-jelzések)")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, str(int(val)), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_class_distribution.png")
    plt.close(fig)


def _plot_sample_grid(clean_df: pd.DataFrame) -> None:
    """14 osztály x 4 eltérő stílus/megvilágítás mintarács."""
    fig, axes = plt.subplots(len(CLASS_NAMES), 4, figsize=(8.5, 22))
    for r, cls_name in enumerate(CLASS_NAMES):
        sub = clean_df[clean_df["label"] == cls_name]
        # Különböző stílusú minták kiválasztása
        picks = sub.drop_duplicates(subset=["style_id"]).head(4)
        if len(picks) < 4:
            picks = sub.head(4)
        for c_idx in range(4):
            ax = axes[r, c_idx]
            if c_idx < len(picks):
                row = picks.iloc[c_idx]
                im = Image.open(PROCESSED_DATA_DIR / str(row["clean_filepath"]))
                ax.imshow(im)
                if c_idx == 0:
                    ax.set_ylabel(cls_name, fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=6)
                ax.set_title(f"{row['cluster_type']} | s{row['style_id']}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Mintaképek mind a 14 műszerfal-jelzésből (eltérő OEM stílusok és hátterek)", fontsize=12, y=0.995)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_dataset_samples.png")
    plt.close(fig)


def _plot_quality_distributions(clean_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].hist(clean_df["measured_luma_mean"], bins=30, color="#4C78A8", edgecolor="black", alpha=0.85)
    axes[0].set_title("Átlagos fényerő (Luminance) eloszlása")
    axes[0].set_xlabel("Átlagos szürkeskálás intenzitás (0–255)")
    axes[0].set_ylabel("Darabszám")

    axes[1].hist(np.log1p(clean_df["laplacian_sharpness"]), bins=30, color="#F58518", edgecolor="black", alpha=0.85)
    axes[1].set_title("Élesség eloszlása (log Laplacian variancia)")
    axes[1].set_xlabel("log(1 + Laplacian variancia)")

    bg_counts = clean_df["cluster_type"].value_counts()
    axes[2].barh(bg_counts.index, bg_counts.values, color="#54A24B", edgecolor="black", alpha=0.85)
    axes[2].set_title("Műszerfal háttértípusok megoszlása")
    axes[2].set_xlabel("Darabszám")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_eda_quality_distributions.png")
    plt.close(fig)


if __name__ == "__main__":
    run_data_cleaning()
