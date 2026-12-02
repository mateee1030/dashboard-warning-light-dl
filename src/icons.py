"""Parametrikus ISO 2575 műszerfal-piktogram renderelő 8 OEM stílussal és valós variációkkal.

Kifejezetten a valós világban (autó-műszerfalak, digitális kijelzők, kézikönyvek,
internetes ikonok) előforduló változatos megjelenésekre tervezve:
- Töltött (solid) és körvonalas (outline) piktogramok
- Fekete/színes/fehér ikonok (sötét műszerfalra ÉS világos/fehér háttérre is!)
- Gyártónként eltérő arányok, vonalvastagságok, tükrözések és feliratok
  (pl. fékrendszer (!) vs (P) vs BRAKE; biztonsági öv szemből ÉS oldalnézetből)
"""

import math
import random
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Valósághű LED + kézikönyv + digitális kijelző színpaletták
COLOR_PALETTES = {
    "red": [
        (235, 32, 32),
        (255, 50, 40),
        (210, 22, 32),
        (248, 68, 48),
        (195, 18, 22),
        (255, 82, 55),
    ],
    "amber": [
        (255, 170, 15),
        (245, 195, 25),
        (255, 138, 18),
        (230, 165, 20),
        (255, 210, 45),
        (215, 130, 10),
    ],
    "blue": [
        (35, 125, 255),
        (25, 90, 235),
        (55, 155, 255),
        (20, 110, 220),
        (75, 175, 255),
    ],
    "green": [
        (35, 215, 75),
        (50, 230, 90),
        (20, 180, 75),
        (65, 210, 55),
        (245, 175, 20),  # Hátsó ködlámpa sárga/narancs!
        (235, 145, 15),
    ],
}


def sample_icon_color(
    default_color: str,
    rng: random.Random,
    domain_mode: str = "dark_led",
) -> Tuple[int, int, int]:
    """Valósághű ikonszín mintavételezése a háttér/domain típusától függően."""
    if domain_mode == "light_bg":
        # Világos/fehér háttéren gyakran fekete, sötétszürke vagy mélyebb árnyalatú színes az ikon
        roll = rng.random()
        if roll < 0.42:
            v = rng.randint(10, 55)
            return (v, v, v)
        palette = COLOR_PALETTES.get(default_color, COLOR_PALETTES["amber"])
        base = rng.choice(palette)
        # Kissé sötétebb, kontrasztosabb árnyalat fehér háttérhez
        return tuple(int(np.clip(c * rng.uniform(0.72, 0.96) + rng.randint(-12, 12), 0, 240)) for c in base)  # type: ignore[return-value]

    if domain_mode == "colored_badge":
        # Színes kerek/négyzet badge-en fehér vagy fekete szimbólum
        if default_color == "amber" and rng.random() < 0.45:
            v = rng.randint(10, 35)
            return (v, v, v)
        v = rng.randint(235, 255)
        return (v, v, v)

    # Sötét műszerfal / digitális LCD: néha fehér/monokróm ikon is előfordul modern digitális óracsoportokon!
    if rng.random() < 0.08:
        v = rng.randint(215, 255)
        return (v, v, v)

    palette = COLOR_PALETTES.get(default_color, COLOR_PALETTES["amber"])
    base = rng.choice(palette)
    return tuple(int(np.clip(c + rng.randint(-20, 20), 10, 255)) for c in base)  # type: ignore[return-value]


def _get_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/verdanab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_wave(
    draw: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    y_center: float,
    amplitude: float,
    cycles: float,
    color: Tuple[int, int, int, int],
    width: int,
    steps: int = 36,
) -> None:
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = x0 + (x1 - x0) * t
        y = y_center + math.sin(t * cycles * 2 * math.pi) * amplitude
        pts.append((x, y))
    draw.line(pts, fill=color, width=width, joint="curve")


def render_icon_rgba(
    class_name: str,
    color_rgb: Tuple[int, int, int],
    style_id: int,
    rng: random.Random,
    canvas_size: int = 256,
) -> Image.Image:
    """Nagy felbontású RGBA műszerfal-ikont rajzol 8 különböző OEM variációval."""
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    c = (*color_rgb, 255)
    S = float(canvas_size)

    # 8 OEM stílus: változó vonalvastagság, kitöltés, arányok
    stroke_scale = [0.78, 0.92, 1.05, 1.22, 0.86, 1.12, 0.98, 1.18][style_id % 8]
    w = max(5, int(round(S * 0.043 * stroke_scale * rng.uniform(0.90, 1.10))))
    w_thin = max(3, int(round(w * 0.72)))
    filled_style = (style_id % 3 == 1)

    if class_name == "check_engine":
        body = [
            (0.24 * S, 0.34 * S),
            (0.60 * S, 0.34 * S),
            (0.68 * S, 0.42 * S),
            (0.75 * S, 0.42 * S),
            (0.75 * S, 0.66 * S),
            (0.66 * S, 0.66 * S),
            (0.58 * S, 0.74 * S),
            (0.32 * S, 0.74 * S),
            (0.24 * S, 0.64 * S),
        ]
        if filled_style:
            draw.polygon(body, fill=c)
        else:
            draw.polygon(body, outline=c, width=w)
            draw.line(body + [body[0]], fill=c, width=w, joint="curve")
        draw.line([(0.33 * S, 0.23 * S), (0.53 * S, 0.23 * S)], fill=c, width=w)
        draw.line([(0.43 * S, 0.23 * S), (0.43 * S, 0.34 * S)], fill=c, width=w)
        draw.line([(0.15 * S, 0.41 * S), (0.15 * S, 0.63 * S)], fill=c, width=w)
        draw.line([(0.15 * S, 0.52 * S), (0.24 * S, 0.52 * S)], fill=c, width=w)
        draw.line([(0.75 * S, 0.54 * S), (0.83 * S, 0.54 * S)], fill=c, width=w)
        draw.line([(0.83 * S, 0.41 * S), (0.83 * S, 0.67 * S)], fill=c, width=w)
        if style_id % 4 == 2 and not filled_style:
            font = _get_font(int(S * 0.10))
            draw.text((0.29 * S, 0.48 * S), "CHECK", fill=c, font=font)
        elif style_id % 4 == 3 and filled_style:
            # Villám kivágás a motorblokk közepén (egyes német/európai autók)
            bolt = [(0.48 * S, 0.42 * S), (0.41 * S, 0.55 * S), (0.49 * S, 0.55 * S), (0.44 * S, 0.67 * S), (0.56 * S, 0.52 * S), (0.48 * S, 0.52 * S)]
            draw.polygon(bolt, fill=(0, 0, 0, 0))

    elif class_name == "oil_pressure":
        can_body = [
            (0.24 * S, 0.46 * S),
            (0.58 * S, 0.46 * S),
            (0.79 * S, 0.37 * S),
            (0.83 * S, 0.43 * S),
            (0.62 * S, 0.68 * S),
            (0.24 * S, 0.68 * S),
        ]
        if filled_style:
            draw.polygon(can_body, fill=c)
        else:
            draw.line(can_body + [can_body[0]], fill=c, width=w, joint="curve")
        handle = [
            (0.24 * S, 0.49 * S),
            (0.12 * S, 0.43 * S),
            (0.12 * S, 0.59 * S),
            (0.24 * S, 0.60 * S),
        ]
        draw.line(handle, fill=c, width=w_thin, joint="curve")
        draw.line([(0.33 * S, 0.36 * S), (0.49 * S, 0.36 * S)], fill=c, width=w_thin)
        draw.line([(0.41 * S, 0.36 * S), (0.41 * S, 0.46 * S)], fill=c, width=w_thin)
        drop_x = 0.85 * S
        drop_y = 0.57 * S
        drop_poly = [
            (drop_x, drop_y - 0.085 * S),
            (drop_x - 0.046 * S, drop_y + 0.02 * S),
            (drop_x, drop_y + 0.075 * S),
            (drop_x + 0.046 * S, drop_y + 0.02 * S),
        ]
        draw.polygon(drop_poly, fill=c)
        draw.ellipse([drop_x - 0.044 * S, drop_y - 0.01 * S, drop_x + 0.044 * S, drop_y + 0.075 * S], fill=c)

    elif class_name == "battery_charge":
        box = [0.17 * S, 0.33 * S, 0.83 * S, 0.77 * S]
        draw.rectangle([0.25 * S, 0.24 * S, 0.36 * S, 0.33 * S], fill=c)
        draw.rectangle([0.64 * S, 0.24 * S, 0.75 * S, 0.33 * S], fill=c)
        if filled_style:
            draw.rectangle(box, fill=c)
            sym_col = (0, 0, 0, 0)
        else:
            draw.rectangle(box, outline=c, width=w)
            sym_col = c
        # +/- oldal variálása (egyes márkáknál balra a +, jobbra a -)
        plus_right = (style_id % 2 == 0)
        mx = 0.34 * S if plus_right else 0.66 * S
        px = 0.66 * S if plus_right else 0.34 * S
        draw.line([(mx - 0.075 * S, 0.55 * S), (mx + 0.075 * S, 0.55 * S)], fill=sym_col, width=w)
        draw.line([(px - 0.075 * S, 0.55 * S), (px + 0.075 * S, 0.55 * S)], fill=sym_col, width=w)
        draw.line([(px, 0.55 * S - 0.075 * S), (px, 0.55 * S + 0.075 * S)], fill=sym_col, width=w)

    elif class_name == "brake_system":
        outer = [0.14 * S, 0.17 * S, 0.86 * S, 0.83 * S]
        draw.arc(outer, start=130, end=230, fill=c, width=w)
        draw.arc(outer, start=-50, end=50, fill=c, width=w)
        if filled_style:
            draw.ellipse([0.26 * S, 0.26 * S, 0.74 * S, 0.74 * S], fill=c)
            inner_col = (0, 0, 0, 0)
        else:
            draw.ellipse([0.26 * S, 0.26 * S, 0.74 * S, 0.74 * S], outline=c, width=w)
            inner_col = c
        if style_id % 4 == 3:
            font = _get_font(int(S * 0.27))
            bbox = draw.textbbox((0, 0), "P", font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((S - tw) / 2, (S - th) / 2 - 0.03 * S), "P", fill=inner_col, font=font)
        else:
            draw.line([(0.50 * S, 0.35 * S), (0.50 * S, 0.54 * S)], fill=inner_col, width=int(w * 1.15))
            r = 0.038 * S
            draw.ellipse([0.50 * S - r, 0.62 * S - r, 0.50 * S + r, 0.62 * S + r], fill=inner_col)

    elif class_name == "abs_warning":
        draw.ellipse([0.23 * S, 0.23 * S, 0.77 * S, 0.77 * S], outline=c, width=w)
        # Egyes autókban van külső ív, másokban csak a kör + ABS
        if style_id % 4 != 3:
            outer = [0.12 * S, 0.15 * S, 0.88 * S, 0.85 * S]
            draw.arc(outer, start=130, end=230, fill=c, width=w)
            draw.arc(outer, start=-50, end=50, fill=c, width=w)
        font = _get_font(int(S * 0.19))
        bbox = draw.textbbox((0, 0), "ABS", font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((S - tw) / 2, (S - th) / 2 - 0.025 * S), "ABS", fill=c, font=font)

    elif class_name == "airbag_srs":
        draw.ellipse([0.55 * S, 0.18 * S, 0.71 * S, 0.34 * S], fill=c)
        draw.line([(0.60 * S, 0.37 * S), (0.52 * S, 0.62 * S)], fill=c, width=int(w * 1.5))
        draw.line([(0.52 * S, 0.62 * S), (0.28 * S, 0.62 * S)], fill=c, width=int(w * 1.35))
        draw.line([(0.28 * S, 0.62 * S), (0.24 * S, 0.81 * S)], fill=c, width=int(w * 1.2))
        if style_id % 3 != 2:
            draw.line([(0.71 * S, 0.42 * S), (0.61 * S, 0.73 * S), (0.37 * S, 0.73 * S)], fill=c, width=w_thin)
        if filled_style:
            draw.ellipse([0.20 * S, 0.23 * S, 0.47 * S, 0.50 * S], fill=c)
        else:
            draw.ellipse([0.20 * S, 0.23 * S, 0.47 * S, 0.50 * S], outline=c, width=w)

    elif class_name == "coolant_temp":
        draw.line([(0.50 * S, 0.17 * S), (0.50 * S, 0.58 * S)], fill=c, width=int(w * 1.2))
        r = 0.068 * S
        draw.ellipse([0.50 * S - r, 0.60 * S - r, 0.50 * S + r, 0.60 * S + r], fill=c)
        ticks = (0.24, 0.34, 0.44) if style_id % 2 == 0 else (0.26, 0.39)
        for frac in ticks:
            draw.line([(0.52 * S, frac * S), (0.66 * S, frac * S)], fill=c, width=w_thin)
        _draw_wave(draw, 0.17 * S, 0.38 * S, 0.62 * S, 0.025 * S, 1.0, c, w_thin)
        _draw_wave(draw, 0.62 * S, 0.83 * S, 0.62 * S, 0.025 * S, 1.0, c, w_thin)
        _draw_wave(draw, 0.17 * S, 0.83 * S, 0.77 * S, 0.028 * S, 2.5, c, w_thin)

    elif class_name == "tpms_tire":
        draw.arc([0.19 * S, 0.21 * S, 0.81 * S, 0.78 * S], start=125, end=245, fill=c, width=w)
        draw.arc([0.19 * S, 0.21 * S, 0.81 * S, 0.78 * S], start=-65, end=55, fill=c, width=w)
        draw.line([(0.28 * S, 0.73 * S), (0.72 * S, 0.73 * S)], fill=c, width=w)
        treads = (0.34, 0.44, 0.56, 0.66) if style_id % 2 == 0 else (0.33, 0.415, 0.50, 0.585, 0.67)
        for tx in treads:
            draw.line([(tx * S, 0.73 * S), (tx * S, 0.82 * S)], fill=c, width=w_thin)
        draw.line([(0.50 * S, 0.30 * S), (0.50 * S, 0.52 * S)], fill=c, width=int(w * 1.15))
        r = 0.038 * S
        draw.ellipse([0.50 * S - r, 0.61 * S - r, 0.50 * S + r, 0.61 * S + r], fill=c)

    elif class_name == "esp_traction":
        roof = [(0.33 * S, 0.21 * S), (0.67 * S, 0.21 * S), (0.73 * S, 0.34 * S), (0.27 * S, 0.34 * S)]
        if filled_style:
            draw.polygon(roof, outline=c, width=w_thin)
            draw.rectangle([0.22 * S, 0.34 * S, 0.78 * S, 0.49 * S], fill=c)
        else:
            draw.line(roof + [roof[0]], fill=c, width=w_thin)
            draw.rectangle([0.22 * S, 0.34 * S, 0.78 * S, 0.49 * S], outline=c, width=w_thin)
        draw.rectangle([0.26 * S, 0.49 * S, 0.38 * S, 0.56 * S], fill=c)
        draw.rectangle([0.62 * S, 0.49 * S, 0.74 * S, 0.56 * S], fill=c)
        for x_base in (0.35 * S, 0.65 * S):
            pts = []
            for i in range(25):
                t = i / 24
                y = 0.58 * S + t * 0.27 * S
                x = x_base + math.sin(t * 2.2 * math.pi) * 0.068 * S
                pts.append((x, y))
            draw.line(pts, fill=c, width=w_thin, joint="curve")

    elif class_name == "seatbelt":
        if style_id % 2 == 0:
            # 1. Szemből nézetű utas + átlós öv (klasszikus ISO 2575)
            draw.ellipse([0.43 * S, 0.15 * S, 0.61 * S, 0.33 * S], fill=c)
            torso = [(0.39 * S, 0.37 * S), (0.63 * S, 0.37 * S), (0.66 * S, 0.66 * S), (0.34 * S, 0.66 * S)]
            if filled_style:
                draw.polygon(torso, fill=c)
                draw.line([(0.34 * S, 0.33 * S), (0.72 * S, 0.72 * S)], fill=(0, 0, 0, 0), width=int(w * 1.45))
            else:
                draw.polygon(torso, outline=c, width=w)
                draw.line([(0.34 * S, 0.33 * S), (0.72 * S, 0.72 * S)], fill=c, width=int(w * 1.35))
            draw.line([(0.36 * S, 0.68 * S), (0.24 * S, 0.81 * S)], fill=c, width=int(w * 1.2))
            draw.line([(0.64 * S, 0.68 * S), (0.70 * S, 0.82 * S)], fill=c, width=int(w * 1.2))
        else:
            # 2. Oldalnézetű ülő alak + átlós biztonsági öv (nagyon gyakori valós autókban!)
            draw.ellipse([0.52 * S, 0.17 * S, 0.68 * S, 0.33 * S], fill=c)
            draw.line([(0.57 * S, 0.37 * S), (0.49 * S, 0.63 * S)], fill=c, width=int(w * 1.6))
            draw.line([(0.49 * S, 0.63 * S), (0.25 * S, 0.63 * S)], fill=c, width=int(w * 1.45))
            draw.line([(0.25 * S, 0.63 * S), (0.21 * S, 0.81 * S)], fill=c, width=int(w * 1.25))
            # Markáns biztonsági öv vonal a válltól az öléig
            draw.line([(0.65 * S, 0.34 * S), (0.35 * S, 0.69 * S)], fill=c, width=w)
            draw.line([(0.68 * S, 0.42 * S), (0.59 * S, 0.74 * S), (0.36 * S, 0.74 * S)], fill=c, width=w_thin)

    elif class_name == "high_beam":
        draw.chord([0.36 * S, 0.27 * S, 0.85 * S, 0.73 * S], start=-90, end=90, outline=c, width=w)
        if filled_style:
            draw.chord([0.40 * S, 0.31 * S, 0.81 * S, 0.69 * S], start=-90, end=90, fill=c)
        n_rays = 5 if style_id % 2 == 0 else 4
        ys = np.linspace(0.31, 0.69, n_rays)
        for y_frac in ys:
            draw.line([(0.15 * S, float(y_frac) * S), (0.48 * S, float(y_frac) * S)], fill=c, width=w_thin)

    elif class_name == "fog_light":
        draw.chord([0.38 * S, 0.27 * S, 0.85 * S, 0.73 * S], start=-90, end=90, outline=c, width=w)
        if filled_style:
            draw.chord([0.42 * S, 0.31 * S, 0.81 * S, 0.69 * S], start=-90, end=90, fill=c)
        slope = 0.11 if style_id % 3 != 2 else 0.0  # Hátsó ködlámpánál gyakran vízszintesek a sugarak!
        for y_frac in (0.34, 0.47, 0.60):
            draw.line([(0.49 * S, y_frac * S), (0.16 * S, (y_frac + slope) * S)], fill=c, width=w_thin)
        pts = []
        for i in range(28):
            t = i / 27
            y = 0.27 * S + t * 0.48 * S
            x = 0.33 * S + math.sin(t * 2.5 * math.pi) * 0.04 * S
            pts.append((x, y))
        draw.line(pts, fill=c, width=w_thin, joint="curve")

    elif class_name == "low_fuel":
        if filled_style:
            draw.rounded_rectangle([0.25 * S, 0.21 * S, 0.60 * S, 0.77 * S], radius=10, fill=c)
            draw.rectangle([0.31 * S, 0.28 * S, 0.54 * S, 0.45 * S], fill=(0, 0, 0, 0))
        else:
            draw.rounded_rectangle([0.25 * S, 0.21 * S, 0.60 * S, 0.77 * S], radius=10, outline=c, width=w)
            draw.rectangle([0.31 * S, 0.28 * S, 0.54 * S, 0.45 * S], outline=c, width=w_thin)
        draw.line([(0.19 * S, 0.78 * S), (0.66 * S, 0.78 * S)], fill=c, width=w)
        hose = [
            (0.60 * S, 0.44 * S),
            (0.70 * S, 0.44 * S),
            (0.70 * S, 0.69 * S),
            (0.79 * S, 0.69 * S),
            (0.79 * S, 0.35 * S),
            (0.70 * S, 0.26 * S),
        ]
        draw.line(hose, fill=c, width=w_thin, joint="curve")

    elif class_name == "door_open":
        draw.rounded_rectangle([0.35 * S, 0.16 * S, 0.65 * S, 0.84 * S], radius=24, outline=c, width=w)
        draw.line([(0.39 * S, 0.34 * S), (0.61 * S, 0.34 * S)], fill=c, width=w_thin)
        draw.line([(0.39 * S, 0.68 * S), (0.61 * S, 0.68 * S)], fill=c, width=w_thin)
        open_left = style_id in (0, 1, 3, 4, 6, 7)
        open_right = style_id in (0, 2, 4, 5, 7)
        if open_left:
            draw.polygon([(0.35 * S, 0.37 * S), (0.13 * S, 0.54 * S), (0.18 * S, 0.58 * S), (0.35 * S, 0.49 * S)], fill=c)
        if open_right:
            draw.polygon([(0.65 * S, 0.37 * S), (0.87 * S, 0.54 * S), (0.82 * S, 0.58 * S), (0.65 * S, 0.49 * S)], fill=c)
        if style_id in (5, 7):
            # Nyitott hátsó ajtó is
            draw.polygon([(0.35 * S, 0.57 * S), (0.15 * S, 0.72 * S), (0.20 * S, 0.76 * S), (0.35 * S, 0.66 * S)], fill=c)
    else:
        raise ValueError(f"Ismeretlen műszerfal osztály: {class_name}")

    # Gyártónként változó vízszintes tükrözés (valós autókban mindkét irány létezik!)
    if class_name in ("check_engine", "oil_pressure", "high_beam", "fog_light", "airbag_srs", "seatbelt", "low_fuel"):
        if rng.random() < 0.35:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    return img
