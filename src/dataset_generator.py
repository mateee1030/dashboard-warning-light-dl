"""Multi-domain műszerfal-adathalmaz generátor és külső fotó integráló modul.

A valós saját fotókon és internetes / kézikönyvi ikonokon való jó általánosításért
(Sim-to-Real domain generalization) 8 különböző vizuális domaint modellezünk:
- 5 sötét műszerfal-háttér (matt műanyag, zongoralakk, digitális LCD, fém, napsütötte)
- 2 világos / fehér háttér (kézikönyv/webes piktogram, nappali világos LCD)
- 1 színes jelvény (kerek/négyzet piros/sárga/kék/zöld badge fehér/fekete ikonnal)
"""

import math
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    DASHBOARD_CLASSES,
    EXTERNAL_DATA_DIR,
    IMG_SIZE,
    RANDOM_SEED,
    RAW_DATA_DIR,
    ensure_directories,
)
from src.icons import COLOR_PALETTES, render_icon_rgba, sample_icon_color
from src.utils import seed_everything

CLUSTER_BACKGROUNDS = [
    "matte_plastic",
    "piano_black",
    "digital_lcd",
    "brushed_metal",
    "sunlit_cluster",
    "white_manual",
    "light_lcd",
    "colored_badge",
]


def _make_dashboard_background(
    size: int,
    cluster_type: str,
    default_color: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Valósághű műszerfal-, digitális kijelző- vagy fehér/badge háttér (RGB float32)."""
    if cluster_type == "white_manual":
        # Tiszta fehér, törtfehér vagy enyhén szürkés kézikönyv/webes háttér
        base = rng.uniform(225, 255)
        bg = np.full((size, size, 3), base, dtype=np.float32)
        bg += np_rng.normal(0, rng.uniform(0.0, 2.5), (size, size, 3))
        return np.clip(bg, 0, 255)

    if cluster_type == "light_lcd":
        # Modern nappali módú világosszürke / ezüst digitális óracsoport
        base = rng.uniform(175, 228)
        bg = np.full((size, size, 3), base, dtype=np.float32)
        bg[:, :, 2] += rng.uniform(-4, 8)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        bg += (xx * rng.uniform(-12, 12) + yy * rng.uniform(-12, 12))[:, :, None]
        bg += np_rng.normal(0, rng.uniform(1.5, 4.5), (size, size, 3))
        return np.clip(bg, 0, 255)

    if cluster_type == "colored_badge":
        # Fehér vagy sötét alapon színes kerek / lekerekített négyzet jelvény
        outer_val = rng.uniform(230, 255) if rng.random() < 0.6 else rng.uniform(15, 45)
        bg_u8 = np.full((size, size, 3), int(outer_val), dtype=np.uint8)
        pil_bg = Image.fromarray(bg_u8, mode="RGB")
        draw = ImageDraw.Draw(pil_bg)
        palette = COLOR_PALETTES.get(default_color, COLOR_PALETTES["amber"])
        badge_col = rng.choice(palette)
        margin = int(size * rng.uniform(0.04, 0.14))
        if rng.random() < 0.55:
            draw.ellipse([margin, margin, size - margin, size - margin], fill=badge_col)
        else:
            draw.rounded_rectangle([margin, margin, size - margin, size - margin], radius=int(size * 0.16), fill=badge_col)
        return np.asarray(pil_bg, dtype=np.float32)

    if cluster_type == "matte_plastic":
        base = rng.uniform(12, 36)
        bg = np.full((size, size, 3), base, dtype=np.float32)
        bg[:, :, 2] += rng.uniform(0, 4)
        bg += np_rng.normal(0, rng.uniform(2.5, 6.5), (size, size, 1))
    elif cluster_type == "piano_black":
        base = rng.uniform(5, 20)
        bg = np.full((size, size, 3), base, dtype=np.float32)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        grad = (xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1)) * rng.uniform(12, 32)
        bg += grad[:, :, None]
    elif cluster_type == "digital_lcd":
        base_r = rng.uniform(8, 24)
        base_g = rng.uniform(12, 30)
        base_b = rng.uniform(20, 48)
        bg = np.stack(
            [
                np.full((size, size), base_r, dtype=np.float32),
                np.full((size, size), base_g, dtype=np.float32),
                np.full((size, size), base_b, dtype=np.float32),
            ],
            axis=-1,
        )
        bg[::2, :, :] *= 0.94
        bg[:, ::3, :] *= 0.97
    elif cluster_type == "brushed_metal":
        base = rng.uniform(20, 48)
        row_noise = np_rng.normal(0, 5.0, (size, 1, 1))
        fine_noise = np_rng.normal(0, 2.5, (size, size, 1))
        bg = np.full((size, size, 3), base, dtype=np.float32) + row_noise + fine_noise
    else:  # sunlit_cluster
        base = rng.uniform(40, 82)
        bg = np.full((size, size, 3), base, dtype=np.float32)
        bg[:, :, 0] += rng.uniform(2, 10)
        bg[:, :, 1] += rng.uniform(1, 6)
        bg += np_rng.normal(0, 5.0, (size, size, 3))

    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
    pil_bg = Image.fromarray(bg_u8, mode="RGB")
    draw = ImageDraw.Draw(pil_bg)

    if rng.random() < 0.55:
        arc_col = int(np.clip(bg.mean() + rng.uniform(16, 48), 25, 120))
        arc_rgb = (arc_col, arc_col, min(255, arc_col + 8))
        offset_x = rng.randint(-size // 2, size // 2)
        offset_y = rng.randint(-size // 2, size // 2)
        rad = rng.randint(int(size * 0.7), int(size * 1.3))
        draw.ellipse([offset_x - rad, offset_y - rad, offset_x + rad, offset_y + rad], outline=arc_rgb, width=rng.randint(1, 2))
        for _ in range(rng.randint(2, 5)):
            ang = rng.uniform(0, 2 * math.pi)
            x1 = offset_x + int(math.cos(ang) * rad)
            y1 = offset_y + int(math.sin(ang) * rad)
            x2 = offset_x + int(math.cos(ang) * (rad - rng.randint(5, 12)))
            y2 = offset_y + int(math.sin(ang) * (rad - rng.randint(5, 12)))
            draw.line([(x1, y1), (x2, y2)], fill=arc_rgb, width=1)

    # Halvány, nem világító szomszédos piktogram-árnyék a szélén
    if rng.random() < 0.30:
        ghost_cls = rng.choice(CLASS_NAMES)
        ghost_val = int(np.clip(bg.mean() + rng.uniform(8, 18), 18, 90))
        ghost_icon = render_icon_rgba(
            ghost_cls,
            (ghost_val, ghost_val, ghost_val),
            style_id=rng.randint(0, 7),
            rng=rng,
            canvas_size=96,
        )
        ghost_icon = ghost_icon.resize((size // 2, size // 2), Image.Resampling.BILINEAR)
        corner_x = rng.choice([-size // 4, int(size * 0.72)])
        corner_y = rng.choice([-size // 5, int(size * 0.70)])
        pil_bg.paste(ghost_icon, (corner_x, corner_y), ghost_icon)

    return np.asarray(pil_bg, dtype=np.float32)


def _apply_perspective_and_scale(
    rgba_img: Image.Image,
    target_size: int,
    rng: random.Random,
    is_clean_manual: bool = False,
) -> Image.Image:
    """Perspektivikus dőlés, elforgatás és méret/pozíció-eltolás."""
    arr = np.asarray(rgba_img)
    h, w = arr.shape[:2]

    if is_clean_manual:
        angle = rng.uniform(-8.0, 8.0)
        scale = rng.uniform(0.62, 0.96)
        tx = rng.uniform(-0.08, 0.08) * w
        ty = rng.uniform(-0.08, 0.08) * h
        jitter = 0.04 * w
    else:
        angle = rng.uniform(-18.0, 18.0)
        scale = rng.uniform(0.46, 0.96)
        tx = rng.uniform(-0.14, 0.14) * w
        ty = rng.uniform(-0.14, 0.14) * h
        jitter = 0.10 * w

    M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M_rot[0, 2] += tx
    M_rot[1, 2] += ty
    warped = cv2.warpAffine(arr, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32(
        [
            [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
            [w + rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
            [w + rng.uniform(-jitter, jitter), h + rng.uniform(-jitter, jitter)],
            [rng.uniform(-jitter, jitter), h + rng.uniform(-jitter, jitter)],
        ]
    )
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(warped, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    out = Image.fromarray(warped, mode="RGBA")
    return out.resize((target_size, target_size), Image.Resampling.LANCZOS)


def generate_dashboard_sample(
    class_name: str,
    style_id: int,
    cluster_type: str,
    rng: random.Random,
    np_rng: np.random.Generator,
    img_size: int = IMG_SIZE,
) -> Tuple[Image.Image, Dict[str, object]]:
    """Egyetlen multi-domain műszerfal-visszajelző képet és metaadatait állítja elő."""
    meta_info = DASHBOARD_CLASSES[class_name]

    if cluster_type in ("white_manual", "light_lcd"):
        domain_mode = "light_bg"
    elif cluster_type == "colored_badge":
        domain_mode = "colored_badge"
    else:
        domain_mode = "dark_led"

    color_rgb = sample_icon_color(meta_info["default_color"], rng, domain_mode=domain_mode)
    icon_rgba = render_icon_rgba(class_name, color_rgb, style_id=style_id, rng=rng, canvas_size=256)

    is_clean_manual = (cluster_type in ("white_manual", "colored_badge") and rng.random() < 0.55)
    icon_warped = _apply_perspective_and_scale(icon_rgba, img_size, rng, is_clean_manual=is_clean_manual)
    bg_rgb = _make_dashboard_background(img_size, cluster_type, meta_info["default_color"], rng, np_rng)

    icon_arr = np.asarray(icon_warped, dtype=np.float32)
    alpha = icon_arr[:, :, 3:4] / 255.0
    rgb_icon = icon_arr[:, :, :3]

    if domain_mode == "dark_led":
        # Sötét műszerfal: időnként éles, bloom nélküli digitális kijelző, máskor LED fényudvar!
        has_bloom = rng.random() < 0.72
        led_intensity = rng.uniform(0.70, 1.18)
        composite = bg_rgb.copy()
        if has_bloom:
            glow_small = cv2.GaussianBlur(rgb_icon * alpha, (0, 0), sigmaX=rng.uniform(2.0, 4.5))
            glow_wide = cv2.GaussianBlur(rgb_icon * alpha, (0, 0), sigmaX=rng.uniform(7.0, 14.0))
            glow_strength = rng.uniform(0.25, 0.80)
            composite = composite + glow_wide * (0.40 * glow_strength) + glow_small * (0.60 * glow_strength)
        core_bright = np.clip(rgb_icon * led_intensity + (18.0 if has_bloom else 0.0), 0, 255)
        composite = composite * (1.0 - alpha * 0.92) + core_bright * (alpha * 0.95)
    else:
        # Világos háttér / színes jelvény: tiszta alfa-kompozitálás (nincs additív LED bloom)
        composite = bg_rgb * (1.0 - alpha) + rgb_icon * alpha

    # Tükröződés / csillanás (főleg valódi fotókon / sötét műszerfalon)
    glare_level = 0.0
    glare_prob = 0.15 if is_clean_manual else 0.42
    if rng.random() < glare_prob:
        glare_level = rng.uniform(0.15, 0.78)
        yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32) / img_size
        angle = rng.uniform(0, math.pi)
        center = rng.uniform(0.15, 0.85)
        dist = np.abs((xx - 0.5) * math.cos(angle) + (yy - 0.5) * math.sin(angle) - (center - 0.5))
        width_band = rng.uniform(0.08, 0.30)
        glare_mask = np.exp(-0.5 * (dist / width_band) ** 2)
        glare_color = np.array([255.0, 250.0, 240.0], dtype=np.float32)
        composite = composite + glare_mask[:, :, None] * glare_color[None, None, :] * (glare_level * 0.55)

    # Esetleges részleges kitakarás
    occluded = False
    if not is_clean_manual and rng.random() < 0.14:
        occluded = True
        side = rng.choice(["left", "right", "top", "bottom"])
        occ_depth = int(img_size * rng.uniform(0.08, 0.18))
        shadow_factor = rng.uniform(0.12, 0.35)
        if side == "left":
            composite[:, :occ_depth, :] *= shadow_factor
        elif side == "right":
            composite[:, -occ_depth:, :] *= shadow_factor
        elif side == "top":
            composite[:occ_depth, :, :] *= shadow_factor
        else:
            composite[-occ_depth:, :, :] *= shadow_factor

    # Fókusz- vagy mozgáselmosódás
    blur_sigma = 0.0
    if rng.random() < (0.18 if is_clean_manual else 0.48):
        blur_sigma = rng.uniform(0.45, 2.25)
        composite = cv2.GaussianBlur(composite, (0, 0), sigmaX=blur_sigma)

    # Kamera zaj / expozíció / fehéregyensúly
    if is_clean_manual:
        noise_sigma = rng.uniform(0.0, 2.5)
        composite = composite + np_rng.normal(0, noise_sigma, composite.shape)
    else:
        exposure = rng.uniform(0.68, 1.28)
        wb_gains = np.array(
            [rng.uniform(0.88, 1.13), rng.uniform(0.90, 1.10), rng.uniform(0.87, 1.14)],
            dtype=np.float32,
        )
        noise_sigma = rng.uniform(2.0, 12.5)
        composite = composite * exposure * wb_gains[None, None, :] + np_rng.normal(0, noise_sigma, composite.shape)

    composite_u8 = np.clip(composite, 0, 255).astype(np.uint8)
    pil_out = Image.fromarray(composite_u8, mode="RGB")

    mean_luma = float(composite_u8.mean())
    if mean_luma < 36:
        brightness_group = "dark"
    elif mean_luma > 130 or glare_level > 0.40:
        brightness_group = "bright_glare"
    else:
        brightness_group = "normal"

    blur_group = "high_blur" if blur_sigma >= 1.2 else ("mild_blur" if blur_sigma > 0.4 else "sharp")

    sample_meta: Dict[str, object] = {
        "style_id": style_id,
        "cluster_type": cluster_type,
        "blur_sigma": round(blur_sigma, 3),
        "blur_group": blur_group,
        "glare_level": round(glare_level, 3),
        "occluded": occluded,
        "mean_brightness": round(mean_luma, 2),
        "brightness_group": brightness_group,
        "jpeg_quality": rng.randint(55, 96),
    }
    return pil_out, sample_meta


def _ingest_external_images(raw_images_dir: Path) -> List[Dict[str, object]]:
    """Beolvassa a `data/external/<osztaly_nev>/*` mappába tett saját/külső képeket."""
    from src.inference_utils import load_image_smart_rgb, pad_to_square

    records: List[Dict[str, object]] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if not EXTERNAL_DATA_DIR.exists():
        return records

    for cls_name in CLASS_NAMES:
        cls_dir = EXTERNAL_DATA_DIR / cls_name
        if not cls_dir.exists():
            continue
        dst_dir = raw_images_dir / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for idx, src_path in enumerate(sorted(cls_dir.iterdir())):
            if src_path.suffix.lower() not in valid_exts:
                continue
            dst_name = f"ext_{cls_name}_{idx:04d}.png"
            dst_path = dst_dir / dst_name
            try:
                rgb_im = pad_to_square(load_image_smart_rgb(src_path))
                rgb_im.save(dst_path, format="PNG")
            except Exception:
                shutil.copy2(src_path, dst_path)
            records.append(
                {
                    "filepath": str(dst_path.relative_to(RAW_DATA_DIR)),
                    "label": cls_name,
                    "source": "external",
                    "vehicle_session_id": f"ext_session_{idx // 5}",
                    "style_id": -1,
                    "cluster_type": "external_photo",
                    "blur_sigma": -1.0,
                    "blur_group": "unknown",
                    "glare_level": -1.0,
                    "occluded": False,
                    "mean_brightness": -1.0,
                    "brightness_group": "external",
                    "injected_issue": "none",
                }
            )
    return records


def build_raw_dataset(
    samples_per_class: int = 350,
    num_sessions_per_class: int = 35,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Felépíti a teljes multi-domain nyers adathalmazt (`data/raw`) és a metaadat-táblát."""
    ensure_directories()
    seed_everything(seed)

    raw_images_dir = RAW_DATA_DIR / "images"
    if raw_images_dir.exists():
        shutil.rmtree(raw_images_dir)
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    records: List[Dict[str, object]] = []
    print(f"[Dataset Generator] {len(CLASS_NAMES)} osztály x {samples_per_class} multi-domain kép generálása...")

    # 35 független jármű/forrás munkamenet, amely lefedi mind a 8 OEM stílust és mind a 8 hátteret
    total_sessions = num_sessions_per_class
    session_profiles = {
        s: {
            "style_id": s % 8,
            "cluster_type": CLUSTER_BACKGROUNDS[s % len(CLUSTER_BACKGROUNDS)],
        }
        for s in range(total_sessions)
    }

    for cls_name in tqdm(CLASS_NAMES, desc="Osztályok generálása"):
        cls_dir = raw_images_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        for i in range(samples_per_class):
            session_idx = i % total_sessions
            profile = session_profiles[session_idx]
            # Egy-egy munkameneten belül konzisztens OEM stílus, kis arányban változó háttér-megvilágítás
            cluster = profile["cluster_type"]
            img, meta = generate_dashboard_sample(
                class_name=cls_name,
                style_id=profile["style_id"],
                cluster_type=cluster,
                rng=rng,
                np_rng=np_rng,
                img_size=IMG_SIZE,
            )

            filename = f"{cls_name}_s{session_idx:02d}_{i:04d}.jpg"
            filepath = cls_dir / filename
            img.save(filepath, format="JPEG", quality=int(meta["jpeg_quality"]))

            records.append(
                {
                    "filepath": str(filepath.relative_to(RAW_DATA_DIR)),
                    "label": cls_name,
                    "source": "synthetic_iso2575",
                    "vehicle_session_id": f"car_session_{session_idx:02d}",
                    "style_id": profile["style_id"],
                    "cluster_type": cluster,
                    "blur_sigma": meta["blur_sigma"],
                    "blur_group": meta["blur_group"],
                    "glare_level": meta["glare_level"],
                    "occluded": meta["occluded"],
                    "mean_brightness": meta["mean_brightness"],
                    "brightness_group": meta["brightness_group"],
                    "injected_issue": "none",
                }
            )

    base_count = len(records)

    # Valós adatgyűjtési hibák szimulálása a nyers rétegben (az adattisztítás tesztelésére)
    n_exact_dups = int(base_count * 0.02)
    for d in range(n_exact_dups):
        src_rec = rng.choice(records[:base_count])
        src_file = RAW_DATA_DIR / str(src_rec["filepath"])
        cls_name = str(src_rec["label"])
        dup_path = raw_images_dir / cls_name / f"{cls_name}_dup_exact_{d:04d}.jpg"
        shutil.copy2(src_file, dup_path)
        dup_rec = dict(src_rec)
        dup_rec["filepath"] = str(dup_path.relative_to(RAW_DATA_DIR))
        dup_rec["injected_issue"] = "exact_duplicate"
        records.append(dup_rec)

    n_near_dups = int(base_count * 0.012)
    for d in range(n_near_dups):
        src_rec = rng.choice(records[:base_count])
        src_file = RAW_DATA_DIR / str(src_rec["filepath"])
        cls_name = str(src_rec["label"])
        dup_path = raw_images_dir / cls_name / f"{cls_name}_dup_near_{d:04d}.jpg"
        with Image.open(src_file) as im:
            im.save(dup_path, format="JPEG", quality=rng.randint(35, 55))
        dup_rec = dict(src_rec)
        dup_rec["filepath"] = str(dup_path.relative_to(RAW_DATA_DIR))
        dup_rec["injected_issue"] = "near_duplicate"
        records.append(dup_rec)

    for k in range(10):
        cls_name = CLASS_NAMES[k % len(CLASS_NAMES)]
        bad_path = raw_images_dir / cls_name / f"{cls_name}_corrupted_{k:02d}.jpg"
        bad_path.write_bytes(b"\xff\xd8\xff\xe0CORRUPTED_TRUNCATED_BYTES" + bytes(k))
        records.append(
            {
                "filepath": str(bad_path.relative_to(RAW_DATA_DIR)),
                "label": cls_name,
                "source": "synthetic_iso2575",
                "vehicle_session_id": f"car_session_{k % total_sessions:02d}",
                "style_id": 0,
                "cluster_type": "corrupted",
                "blur_sigma": -1.0,
                "blur_group": "unknown",
                "glare_level": -1.0,
                "occluded": False,
                "mean_brightness": -1.0,
                "brightness_group": "unknown",
                "injected_issue": "corrupted_file",
            }
        )

    for k in range(24):
        cls_name = CLASS_NAMES[k % len(CLASS_NAMES)]
        out_path = raw_images_dir / cls_name / f"{cls_name}_outlier_{k:02d}.jpg"
        if k % 2 == 0:
            arr = np_rng.integers(0, 5, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            issue = "dark_blank_outlier"
        else:
            arr = np_rng.integers(250, 256, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            issue = "overexposed_outlier"
        Image.fromarray(arr, mode="RGB").save(out_path, format="JPEG", quality=85)
        records.append(
            {
                "filepath": str(out_path.relative_to(RAW_DATA_DIR)),
                "label": cls_name,
                "source": "synthetic_iso2575",
                "vehicle_session_id": f"car_session_{k % total_sessions:02d}",
                "style_id": 0,
                "cluster_type": "outlier",
                "blur_sigma": 0.0,
                "blur_group": "sharp",
                "glare_level": 1.0 if "overexposed" in issue else 0.0,
                "occluded": False,
                "mean_brightness": float(arr.mean()),
                "brightness_group": "outlier",
                "injected_issue": issue,
            }
        )

    for k in range(8):
        cls_name = CLASS_NAMES[k % len(CLASS_NAMES)]
        tiny_path = raw_images_dir / cls_name / f"{cls_name}_tiny_{k:02d}.jpg"
        arr = np_rng.integers(20, 200, size=(16, 16, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(tiny_path, format="JPEG", quality=70)
        records.append(
            {
                "filepath": str(tiny_path.relative_to(RAW_DATA_DIR)),
                "label": cls_name,
                "source": "synthetic_iso2575",
                "vehicle_session_id": f"car_session_{k % total_sessions:02d}",
                "style_id": 0,
                "cluster_type": "tiny_thumbnail",
                "blur_sigma": 0.0,
                "blur_group": "unknown",
                "glare_level": 0.0,
                "occluded": False,
                "mean_brightness": float(arr.mean()),
                "brightness_group": "unknown",
                "injected_issue": "tiny_resolution",
            }
        )

    ext_records = _ingest_external_images(raw_images_dir)
    if ext_records:
        print(f"[Dataset Generator] {len(ext_records)} külső/saját kép beolvasva a data/external mappából.")
        records.extend(ext_records)

    df = pd.DataFrame(records)
    df.to_csv(RAW_DATA_DIR / "raw_metadata.csv", index=False, encoding="utf-8")

    print(
        f"[Dataset Generator] Kész! Összes nyers rekord: {len(df)} "
        f"(tiszta alap: {base_count}, külső: {len(ext_records)}, "
        f"szimulált adathibák: {len(df) - base_count - len(ext_records)})."
    )
    return df


if __name__ == "__main__":
    build_raw_dataset()
