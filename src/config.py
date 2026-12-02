"""Központi konfiguráció a műszerfal-jelzések azonosításához (ISO 2575)."""

from pathlib import Path
from typing import Dict, List

# Könyvtárstruktúra
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Reprodukálhatóság
RANDOM_SEED = 42

# Képméret (160x160: élesebb részletek az apró feliratokhoz pl. ABS/CHECK, RX 7800 XT-n villámgyors)
IMG_SIZE = 160
NUM_CLASSES = 14

# 14 szabványos (ISO 2575) műszerfal-visszajelző metaadatai
DASHBOARD_CLASSES: Dict[str, Dict[str, str]] = {
    "check_engine": {
        "hu_name": "Motorhiba (Check Engine / MIL)",
        "severity": "Figyelmeztető (Sárga)",
        "default_color": "amber",
        "advice": "Motorvezérlési vagy emissziós hiba. Folyamatos világításnál keress fel szervizt; villogás esetén azonnal csökkentsd a terhelést és állj meg biztonságosan.",
    },
    "oil_pressure": {
        "hu_name": "Alacsony olajnyomás",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "AZONNAL állj meg biztonságos helyen és állítsd le a motort! Ellenőrizd az olajszintet, különben súlyos motorkárosodás léphet fel.",
    },
    "battery_charge": {
        "hu_name": "Akkumulátor / Töltésrendszer hiba",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "A generátor nem tölti megfelelően az akkumulátort. Kapcsold ki a nem szükséges fogyasztókat és mielőbb menj szervizbe.",
    },
    "brake_system": {
        "hu_name": "Fékrendszer / Kézifék figyelmeztetés",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "Ellenőrizd, hogy kiengedted-e a kéziféket. Ha továbbra is világít, alacsony a fékfolyadékszint vagy fékhiba áll fenn – ne folytasd az utat!",
    },
    "abs_warning": {
        "hu_name": "ABS (Blokkolásgátló) hiba",
        "severity": "Figyelmeztető (Sárga)",
        "default_color": "amber",
        "advice": "A hagyományos fékrendszer működik, de vészfékezéskor a kerekek blokkolhatnak. Vezess óvatosan és ellenőriztesd szervizben.",
    },
    "airbag_srs": {
        "hu_name": "Légzsák (SRS) rendszer hiba",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "Baleset esetén a légzsákok vagy övfeszítők nem feltétlenül aktiválódnak. Mielőbbi szakszervizes diagnosztika szükséges.",
    },
    "coolant_temp": {
        "hu_name": "Hűtőfolyadék túlmelegedés",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "A motor túlmelegedett! Állj meg biztonságosan, állítsd le a motort és várd meg, míg lehűl, mielőtt ellenőrzöd a hűtőfolyadékot.",
    },
    "tpms_tire": {
        "hu_name": "Alacsony guminyomás (TPMS)",
        "severity": "Figyelmeztető (Sárga)",
        "default_color": "amber",
        "advice": "Legalább egy gumiabroncs nyomása az előírt érték alatt van. Ellenőrizd a kerekeket és fújd fel az előírt nyomásra a következő benzinkúton.",
    },
    "esp_traction": {
        "hu_name": "Menetstabilizáló (ESP / Kipörgésgátló)",
        "severity": "Figyelmeztető (Sárga)",
        "default_color": "amber",
        "advice": "Villogás esetén a rendszer aktívan korrigálja a tapadásvesztést; folyamatos világításnál az ESP ki van kapcsolva vagy meghibásodott.",
    },
    "seatbelt": {
        "hu_name": "Biztonsági öv nincs becsatolva",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "Csatold be a vezető- és utasoldali biztonsági öveket elindulás előtt.",
    },
    "high_beam": {
        "hu_name": "Távolsági fényszóró aktív",
        "severity": "Tájékoztató (Kék)",
        "default_color": "blue",
        "advice": "A távolsági fényszóró be van kapcsolva. Szembejövő forgalom esetén válts tompított fényre.",
    },
    "fog_light": {
        "hu_name": "Ködlámpa aktív",
        "severity": "Tájékoztató (Zöld/Sárga)",
        "default_color": "green",
        "advice": "A ködfényszóró aktív. Jó látási viszonyok között kapcsold ki, hogy ne vakítsd a többi közlekedőt.",
    },
    "low_fuel": {
        "hu_name": "Alacsony üzemanyagszint",
        "severity": "Figyelmeztető (Sárga)",
        "default_color": "amber",
        "advice": "Tartalékon az üzemanyagszint, mielőbb tankolj.",
    },
    "door_open": {
        "hu_name": "Nyitott ajtó",
        "severity": "Kritikus (Piros)",
        "default_color": "red",
        "advice": "Legalább egy ajtó vagy a csomagtartó nincs teljesen becsukva. Ellenőrizd elindulás előtt.",
    },
}

CLASS_NAMES: List[str] = list(DASHBOARD_CLASSES.keys())
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# ImageNet normalizációs paraméterek (Transfer learning modellekhez és konzisztens összehasonlításhoz)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def ensure_directories() -> None:
    """Létrehozza a projekt összes szükséges könyvtárát."""
    for d in [
        DATA_DIR,
        RAW_DATA_DIR,
        EXTERNAL_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
