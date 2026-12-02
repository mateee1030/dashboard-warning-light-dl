"""Valós saját fotókhoz és internetes ikonokhoz optimalizált előfeldolgozás és TTA inferencia.

Megoldott valós problémák:
1. EXIF elforgatás javítása (okostelefonos fotók helyes tájolása).
2. Átlátszó PNG-k (RGBA/LA/P) intelligens kompozitálása (sötét ikon fehér háttérre,
   világos/színes ikon sötét műszerfal-háttérre – soha nem tűnik el fekete-feketében!).
3. Képarány-megtartó négyzetes kiegészítés (`pad_to_square`), hogy 16:9 / 4:3 fotók ne
   torzítsák el a kör alakú visszajelzőket (pl. fék, ABS).
4. Automatikus ikon-kivágás (`auto_crop_icon`): megtalálja a háttértől elütő,
   világító vagy kontrasztos visszajelző régiót szélesebb fotókon.
5. Test-Time Augmentation (TTA): 6 különböző nézet valószínűségeinek átlagolása
   egyetlen gyors GPU batch-ben a stabilabb és pontosabb predikcióért.
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.config import IMG_SIZE


def load_image_smart_rgb(image_path: Path) -> Image.Image:
    """Betölt egy képet EXIF tájolással és intelligens átlátszóság (RGBA) kezeléssel."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = im.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.float32)
            alpha = arr[:, :, 3:4] / 255.0
            rgb = arr[:, :, :3]
            visible = rgb[arr[:, :, 3] > 64]
            if len(visible) > 0:
                mean_luma = float(visible.mean())
                bg_val = 250.0 if mean_luma < 115.0 else 18.0
            else:
                bg_val = 250.0
            comp = rgb * alpha + bg_val * (1.0 - alpha)
            return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")
        return im.convert("RGB").copy()


def _border_median_rgb(arr: np.ndarray) -> Tuple[int, int, int]:
    """A kép széleinek medián színe (természetes hátterű kiegészítéshez)."""
    h, w = arr.shape[:2]
    b = max(2, min(h, w) // 20)
    border_pixels = np.concatenate(
        [
            arr[:b, :, :].reshape(-1, 3),
            arr[-b:, :, :].reshape(-1, 3),
            arr[:, :b, :].reshape(-1, 3),
            arr[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(border_pixels, axis=0)
    return int(med[0]), int(med[1]), int(med[2])


def pad_to_square(pil_img: Image.Image) -> Image.Image:
    """Képarány-megtartó négyzetes kiegészítés a szegély medián színével."""
    w, h = pil_img.size
    if w == h:
        return pil_img
    arr = np.asarray(pil_img, dtype=np.uint8)
    fill = _border_median_rgb(arr)
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(pil_img, ((side - w) // 2, (side - h) // 2))
    return canvas


def center_zoom_crop(pil_img: Image.Image, crop_fraction: float = 1.0) -> Image.Image:
    """Középre nagyító (zoom) kivágás; crop_fraction=1.0 esetén változatlan."""
    frac = float(np.clip(crop_fraction, 0.25, 1.0))
    if frac >= 0.99:
        return pil_img
    w, h = pil_img.size
    nw = max(16, int(round(w * frac)))
    nh = max(16, int(round(h * frac)))
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    return pil_img.crop((x0, y0, x0 + nw, y0 + nh))


def auto_crop_icon(pil_img: Image.Image) -> Tuple[Image.Image, bool]:
    """Automatikusan megkeresi és kivágja a háttértől elütő műszerfal-ikont.

    Különösen hasznos szélesebb telefonos fotóknál vagy nagy fehér margójú webes ikonoknál.
    Ha nincs egyértelműen elkülönülő előtér-régió, biztonságosan visszaadja az eredeti
    képarány-megtartó négyzetet.
    """
    arr = np.asarray(pil_img, dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 24 or w < 24:
        return pad_to_square(pil_img), False

    bg_rgb = np.array(_border_median_rgb(arr), dtype=np.float32)
    # Színtávolság a szegély-háttértől + kis Gauss-simítás a zaj ellen
    diff = np.linalg.norm(arr.astype(np.float32) - bg_rgb[None, None, :], axis=2)
    diff_blur = cv2.GaussianBlur(diff, (0, 0), sigmaX=max(1.0, min(h, w) / 90.0))

    max_d = float(diff_blur.max())
    if max_d < 22.0:
        return pad_to_square(pil_img), False

    norm_u8 = np.clip(diff_blur / (max_d + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    # Otsu küszöbölés + minimális kontraszt-küszöb
    otsu_thr, _ = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu_thr), 38.0)
    mask = (norm_u8 >= thr).astype(np.uint8) * 255

    # Morfológiai tisztítás (apró zajpontok eltávolítása, közeli vonalak összekapcsolása)
    k = max(3, int(round(min(h, w) * 0.025)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return pad_to_square(pil_img), False

    # A kép középpontjához közeli, szignifikáns méretű komponensek kiválasztása
    img_area = float(h * w)
    cx_img, cy_img = w / 2.0, h / 2.0
    max_dist = np.hypot(cx_img, cy_img)

    scored = []
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < img_area * 0.0025:
            continue
        cx, cy = centroids[lbl]
        dist_norm = np.hypot(cx - cx_img, cy - cy_img) / (max_dist + 1e-6)
        # Súlyozzuk a központi helyzetet és a színtávolság-erősséget
        comp_strength = float(diff_blur[labels == lbl].mean())
        score = comp_strength * (1.25 - 0.85 * dist_norm) * np.sqrt(area / img_area)
        scored.append((score, lbl))

    if not scored:
        return pad_to_square(pil_img), False

    scored.sort(reverse=True)
    # A legerősebb komponens körüli, egy ikonhoz tartozó (pl. fék (!) + külső ívek) komponensek egyesítése
    top_score = scored[0][0]
    best_lbl = scored[0][1]
    bx, by, bw, bh, _ = stats[best_lbl]
    x1, y1, x2, y2 = bx, by, bx + bw, by + bh

    expand_r = max(bw, bh) * 0.65 + min(h, w) * 0.12
    for sc, lbl in scored[1:]:
        if sc < top_score * 0.18:
            continue
        lx, ly, lw, lh, _ = stats[lbl]
        # Csak a fő komponens közvetlen közelében lévő elemeket (pl. fénysugarak, hullámvonal) vonjuk be
        if (lx + lw >= x1 - expand_r) and (lx <= x2 + expand_r) and (ly + lh >= y1 - expand_r) and (ly <= y2 + expand_r):
            x1 = min(x1, lx)
            y1 = min(y1, ly)
            x2 = max(x2, lx + lw)
            y2 = max(y2, ly + lh)

    box_w = x2 - x1
    box_h = y2 - y1
    area_ratio = (box_w * box_h) / img_area
    # Ha túl nagy (>88%) vagy gyanúsan pici (<2%), inkább hagyjuk a négyzetes kiegészítést
    if area_ratio < 0.02 or area_ratio > 0.88:
        return pad_to_square(pil_img), False

    # Négyzetes kivágás 22% biztonsági margóval
    side = int(round(max(box_w, box_h) * 1.44))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    nx1 = int(round(cx - side / 2.0))
    ny1 = int(round(cy - side / 2.0))
    nx2 = nx1 + side
    ny2 = ny1 + side

    fill = tuple(int(v) for v in bg_rgb)
    out = Image.new("RGB", (side, side), fill)
    src_x1, src_y1 = max(0, nx1), max(0, ny1)
    src_x2, src_y2 = min(w, nx2), min(h, ny2)
    cropped_part = pil_img.crop((src_x1, src_y1, src_x2, src_y2))
    out.paste(cropped_part, (src_x1 - nx1, src_y1 - ny1))
    return out, True


def predict_with_tta(
    model: nn.Module,
    pil_rgb: Image.Image,
    eval_tf,
    device: torch.device,
    img_size: int = IMG_SIZE,
    use_auto_roi: bool = True,
    use_tta: bool = True,
    zoom_fraction: float = 1.0,
) -> Tuple[np.ndarray, Image.Image, bool]:
    """Robusztus inferencia Auto-ROI-val, képarány-védelemmel és 6-nézetes TTA-val."""
    zoomed = center_zoom_crop(pil_rgb, zoom_fraction)
    sq_full = pad_to_square(zoomed)

    if use_auto_roi:
        primary_img, roi_applied = auto_crop_icon(zoomed)
    else:
        primary_img, roi_applied = sq_full, False

    primary_resized = primary_img.resize((img_size, img_size), Image.Resampling.LANCZOS)

    views = [primary_resized]
    if use_tta:
        fill = _border_median_rgb(np.asarray(primary_resized, dtype=np.uint8))
        views.extend(
            [
                sq_full.resize((img_size, img_size), Image.Resampling.LANCZOS),
                center_zoom_crop(primary_img, 0.86).resize((img_size, img_size), Image.Resampling.LANCZOS),
                ImageOps.autocontrast(primary_resized, cutoff=1),
                primary_resized.rotate(6, resample=Image.Resampling.BILINEAR, fillcolor=fill),
                primary_resized.rotate(-6, resample=Image.Resampling.BILINEAR, fillcolor=fill),
            ]
        )

    batch = torch.stack([eval_tf(v) for v in views], dim=0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(batch)
        probs = F.softmax(logits, dim=1).cpu().numpy()

    # Súlyozott átlagolás (a fő nézet nagyobb súllyal szerepel)
    if len(views) > 1:
        weights = np.array([0.30, 0.16, 0.16, 0.16, 0.11, 0.11], dtype=np.float32)
        avg_probs = (probs * weights[:, None]).sum(axis=0)
    else:
        avg_probs = probs[0]

    return avg_probs, primary_resized, roi_applied
