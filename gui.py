"""PyCharmból közvetlenül indítható asztali GUI a műszerfal-jelzés mélytanulási projekthez.

Indítás PyCharmból:
    Nyisd meg a `gui.py` fájlt és kattints a zöld Run (▶) gombra
    (győződj meg róla, hogy a projekt `.venv` Python értelmezője van kiválasztva).

Indítás terminálból:
    .venv\\Scripts\\python.exe gui.py

Funkciók (6 fül):
    1. Áttekintés & Pipeline: KPI-k, 14 ISO 2575 osztály, háttérben futtatható pipeline és élő napló
    2. Adatkészlet & Tisztítás: adattisztítási statisztikák + interaktív szűrhető képböngésző
    3. Tanítás Részletesen: interaktív Matplotlib tanulási görbék, epoch-ról epoch-ra tábla, ablációs nézet
    4. Kiértékelés & Hibaelemzés: modell-összehasonlítás, osztályonkénti metrikák, alcsoportok, hibakereső
    5. Ábrák & Grad-CAM Galéria: összes generált riport-ábra nagy felbontású nézegetővel
    6. Élő Predikció & Grad-CAM: saját vagy véletlen tesztkép azonosítása élő Grad-CAM hőtérképpel
"""

import atexit
import os
import queue
import random
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Dict, List, Optional

os.environ["DASHBOARD_GUI"] = "1"

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

from src.config import (
    CLASS_NAMES,
    DASHBOARD_CLASSES,
    EXTERNAL_DATA_DIR,
    FIGURES_DIR,
    IMG_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
)
from src.utils import get_device, get_device_label, load_json

# Sötét autós műszerfal színpaletta
BG_DARK = "#141821"
BG_CARD = "#1D2330"
BG_INPUT = "#252C3D"
FG_TEXT = "#F1F5F9"
FG_MUTED = "#94A3B8"
ACCENT_BLUE = "#3B82F6"
ACCENT_GREEN = "#22C55E"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
BORDER_COL = "#2D3748"

FIGURE_DESCRIPTIONS: Dict[str, str] = {
    "01_cleaning_summary.png": "Adattisztítás összesítő (nyers -> tiszta képek, eltávolított hibák)",
    "02_class_distribution.png": "Tisztított adathalmaz osztályeloszlása (14 ISO 2575 jelzés)",
    "03_dataset_samples.png": "Mintaképek mind a 14 osztályból (eltérő OEM stílusok és hátterek)",
    "04_eda_quality_distributions.png": "Fényerő, élesség (Laplacian) és műszerfal-háttér eloszlások",
    "05_split_distribution.png": "Csoport-tudatos Train / Validation / Test felosztás osztályonként",
    "06_learning_curves_main_models.png": "Fő mélytanulási modellek tanulási görbéi (Loss & Accuracy)",
    "07_learning_curves_ablation.png": "Ablációs kísérlet: AdamW vs SGD és Regularizáció (Aug+Dropout) hatása",
    "08_model_comparison_test.png": "Modellek összehasonlítása a független teszthalmazon + CPU sebesség",
    "09_confusion_matrix_best_model.png": "Konfúziós mátrix – Legjobb mélytanulási modell",
    "09b_confusion_matrix_baseline.png": "Konfúziós mátrix – Klasszikus ML Baseline (HOG+HSV+LogReg)",
    "10_roc_curves_best_model.png": "Multi-class ROC / AUC görbék (One-vs-Rest) – Legjobb modell",
    "11_error_analysis_subgroups.png": "Alcsoport-szintű hibaelemzés (fényerő, elmosódás, kitakarás)",
    "12_error_gallery.png": "Tévesen osztályozott és legbizonytalanabb tesztképek galériája",
    "13_gradcam_correct_examples.png": "Grad-CAM hőtérképek – Helyes predikciók magyarázata",
    "14_gradcam_hard_examples.png": "Grad-CAM hibaelemzés – Téves / bizonytalan esetek",
    "15_embedding_tsne.png": "t-SNE 2D jellemzőtér vizualizáció a teszthalmazon",
}


def _severity_color(severity_str: str) -> str:
    s = severity_str.lower()
    if "piros" in s or "kritikus" in s:
        return ACCENT_RED
    if "sárga" in s or "figyelmeztető" in s:
        return ACCENT_AMBER
    if "kék" in s:
        return ACCENT_BLUE
    return ACCENT_GREEN


def _style_dark_axes(ax) -> None:
    ax.set_facecolor("#191E2A")
    ax.tick_params(colors=FG_TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(FG_TEXT)
    ax.yaxis.label.set_color(FG_TEXT)
    ax.title.set_color(FG_TEXT)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color="#334155", alpha=0.45, linestyle="--")


class DashboardProjectGUI(tk.Tk):
    """Fő asztali alkalmazás a műszerfal-jelzés projekt interaktív vizsgálatához."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Műszerfal-jelzések Azonosítása – Deep Learning Projekt & Tanítási Felügyelő")
        self.geometry("1400x880")
        self.minsize(1180, 740)
        self.configure(bg=BG_DARK)

        self._setup_styles()

        # Megosztott betöltött riportok / adatok
        self.cleaning_report: Optional[dict] = None
        self.split_report: Optional[dict] = None
        self.baseline_summary: Optional[dict] = None
        self.training_summary: Optional[dict] = None
        self.eval_report: Optional[dict] = None
        self.train_histories: Dict[str, dict] = {}
        self.dataset_df: Optional[pd.DataFrame] = None
        self.test_preds_df: Optional[pd.DataFrame] = None

        # Futtató háttérszál log-sor
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._running_process: Optional[subprocess.Popen] = None

        # Kép referenciák (GC ellen)
        self._img_refs: Dict[str, ImageTk.PhotoImage] = {}

        self._build_header()
        self._build_tabs()
        self.refresh_all_data()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        atexit.register(self._cleanup_process)
        self.after(150, self._poll_log_queue)

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=BG_DARK, foreground=FG_TEXT, font=("Segoe UI", 9))
        style.configure("TFrame", background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD, relief="flat")
        style.configure("TLabel", background=BG_DARK, foreground=FG_TEXT)
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT)
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG_DARK, foreground=FG_TEXT, font=("Segoe UI", 14, "bold"))
        style.configure("Section.TLabel", background=BG_CARD, foreground=FG_TEXT, font=("Segoe UI", 11, "bold"))
        style.configure("KPIVal.TLabel", background=BG_CARD, foreground=ACCENT_BLUE, font=("Segoe UI", 16, "bold"))
        style.configure("KPILbl.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))

        style.configure("TNotebook", background=BG_DARK, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=BG_CARD,
            foreground=FG_MUTED,
            padding=(14, 8),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", ACCENT_BLUE)],
            foreground=[("selected", "#FFFFFF")],
        )

        style.configure(
            "Accent.TButton",
            background=ACCENT_BLUE,
            foreground="#FFFFFF",
            padding=(12, 6),
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map("Accent.TButton", background=[("active", "#2563EB"), ("disabled", "#334155")])

        style.configure(
            "Secondary.TButton",
            background=BG_INPUT,
            foreground=FG_TEXT,
            padding=(10, 6),
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.map("Secondary.TButton", background=[("active", "#334155")])

        style.configure(
            "Treeview",
            background=BG_CARD,
            foreground=FG_TEXT,
            fieldbackground=BG_CARD,
            rowheight=24,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background=BG_INPUT,
            foreground=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map("Treeview", background=[("selected", ACCENT_BLUE)], foreground=[("selected", "#FFFFFF")])

        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_INPUT,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )
        style.map("TCombobox", fieldbackground=[("readonly", BG_INPUT)], selectbackground=[("readonly", BG_INPUT)])

    def _build_header(self) -> None:
        hdr = ttk.Frame(self, padding=(16, 10, 16, 6))
        hdr.pack(fill="x")

        left = ttk.Frame(hdr)
        left.pack(side="left", fill="x", expand=True)
        ttk.Label(
            left,
            text="Műszerfalon Felvillanó Jelzések Azonosítása (ISO 2575)",
            style="Title.TLabel",
        ).pack(anchor="w")
        dev_str = get_device_label(get_device())
        ttk.Label(
            left,
            text=f"Mélytanulási Projekt Vezérlőpult  •  Hardver: {dev_str}  •  Mappa: {PROJECT_ROOT}",
            foreground=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        right = ttk.Frame(hdr)
        right.pack(side="right")
        self.status_badge = tk.Label(
            right,
            text="  Készen áll  ",
            bg=BG_INPUT,
            fg=ACCENT_GREEN,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=4,
        )
        self.status_badge.pack(side="left", padx=(0, 10))
        ttk.Button(right, text="⟳ Adatok frissítése", style="Accent.TButton", command=self.refresh_all_data).pack(
            side="left"
        )

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        self.tab_overview = ttk.Frame(self.notebook, padding=10)
        self.tab_dataset = ttk.Frame(self.notebook, padding=10)
        self.tab_training = ttk.Frame(self.notebook, padding=10)
        self.tab_eval = ttk.Frame(self.notebook, padding=10)
        self.tab_figures = ttk.Frame(self.notebook, padding=10)
        self.tab_predict = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_overview, text="  1. Áttekintés & Pipeline  ")
        self.notebook.add(self.tab_dataset, text="  2. Adatkészlet & Tisztítás  ")
        self.notebook.add(self.tab_training, text="  3. Tanítás Részletesen  ")
        self.notebook.add(self.tab_eval, text="  4. Kiértékelés & Hibaelemzés  ")
        self.notebook.add(self.tab_figures, text="  5. Ábrák & Grad-CAM Galéria  ")
        self.notebook.add(self.tab_predict, text="  6. Élő Kipróbálás  ")

        self._build_overview_tab()
        self._build_dataset_tab()
        self._build_training_tab()
        self._build_eval_tab()
        self._build_figures_tab()
        self._build_predict_tab()

    # =========================================================================
    # 1. FÜL: ÁTTEKINTÉS & PIPELINE
    # =========================================================================
    def _build_overview_tab(self) -> None:
        # KPI sor
        kpi_row = ttk.Frame(self.tab_overview)
        kpi_row.pack(fill="x", pady=(0, 10))

        self.kpi_vars: Dict[str, tk.StringVar] = {}
        kpi_defs = [
            ("clean_images", "Tisztított képek", ACCENT_BLUE),
            ("split_info", "Train / Val / Test", ACCENT_GREEN),
            ("best_model", "Legjobb modell (Val)", ACCENT_AMBER),
            ("test_acc", "Teszt Accuracy", ACCENT_GREEN),
            ("test_f1", "Teszt Macro-F1", ACCENT_GREEN),
            ("latency", "Inferencia (GPU/CPU)", ACCENT_BLUE),
        ]
        for key, label, color in kpi_defs:
            card = ttk.Frame(kpi_row, style="Card.TFrame", padding=(12, 10))
            card.pack(side="left", fill="x", expand=True, padx=4)
            ttk.Label(card, text=label, style="KPILbl.TLabel").pack(anchor="w")
            var = tk.StringVar(value="–")
            self.kpi_vars[key] = var
            lbl = tk.Label(card, textvariable=var, bg=BG_CARD, fg=color, font=("Segoe UI", 13, "bold"))
            lbl.pack(anchor="w", pady=(3, 0))

        # Középső rész: bal oldalon 14 osztály táblázat, jobb oldalon pipeline futtató + élő konzol
        body = ttk.PanedWindow(self.tab_overview, orient="horizontal")
        body.pack(fill="both", expand=True)

        # Bal: 14 osztály
        left_card = ttk.Frame(body, style="Card.TFrame", padding=10)
        body.add(left_card, weight=3)
        ttk.Label(left_card, text="14 szabványos (ISO 2575) műszerfal-jelzés", style="Section.TLabel").pack(
            anchor="w", pady=(0, 6)
        )

        cols = ("class", "hu_name", "severity", "train", "val", "test")
        self.overview_cls_tree = ttk.Treeview(left_card, columns=cols, show="headings", height=16)
        headers = [
            ("class", "Osztály ID", 115),
            ("hu_name", "Magyar megnevezés", 215),
            ("severity", "Súlyosság", 135),
            ("train", "Train", 55),
            ("val", "Val", 50),
            ("test", "Test", 50),
        ]
        for col_id, txt, width in headers:
            self.overview_cls_tree.heading(col_id, text=txt)
            self.overview_cls_tree.column(col_id, width=width, anchor="center" if col_id in ("train", "val", "test") else "w")
        self.overview_cls_tree.pack(fill="both", expand=True)

        # Jobb: Pipeline futtatás & élő napló
        right_card = ttk.Frame(body, style="Card.TFrame", padding=10)
        body.add(right_card, weight=2)
        ttk.Label(right_card, text="Tanítás és Pipeline vezérlés", style="Section.TLabel").pack(
            anchor="w", pady=(0, 2)
        )
        ttk.Label(
            right_card,
            text="A tanítás kizárólag az alkalmazás futása alatt aktív – bezáráskor azonnal leáll.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(0, 8))

        btn_grid = ttk.Frame(right_card, style="Card.TFrame")
        btn_grid.pack(fill="x", pady=(0, 8))
        actions = [
            ("▶ Teljes Multi-Domain Pipeline újrafuttatása (Radeon GPU)", [sys.executable, "-u", "run_all.py"]),
            (
                "Hátralévő tanítás folytatása + Kiértékelés + Grad-CAM",
                [
                    sys.executable,
                    "-u",
                    "-c",
                    "from src.train import run_all_training_experiments; from src.evaluate import run_test_evaluation; from src.interpretability import run_interpretability; run_all_training_experiments(skip_existing=True); run_test_evaluation(); run_interpretability()",
                ],
            ),
            ("Csak Adatgenerálás + Tisztítás + Split", [sys.executable, "-u", "-c", "from src.dataset_generator import build_raw_dataset; from src.data_cleaning import run_data_cleaning; from src.data_split import create_leak_free_splits; build_raw_dataset(); run_data_cleaning(); create_leak_free_splits()"]),
            ("Csak Teszt Kiértékelés + Grad-CAM", [sys.executable, "-u", "-c", "from src.evaluate import run_test_evaluation; from src.interpretability import run_interpretability; run_test_evaluation(); run_interpretability()"]),
        ]
        self._pipeline_buttons: List[ttk.Button] = []
        for idx, (label, cmd) in enumerate(actions):
            st = "Accent.TButton" if idx == 0 else "Secondary.TButton"
            b = ttk.Button(btn_grid, text=label, style=st, command=lambda c=cmd, l=label: self._run_background_cmd(c, l))
            b.pack(fill="x", pady=2)
            self._pipeline_buttons.append(b)

        self.stop_btn = ttk.Button(
            btn_grid, text="■ Futó folyamat leállítása", style="Secondary.TButton", command=self._stop_running_cmd, state="disabled"
        )
        self.stop_btn.pack(fill="x", pady=(4, 0))

        ttk.Label(right_card, text="Élő futtatási napló:", style="Muted.TLabel").pack(anchor="w", pady=(8, 3))
        self.console_text = scrolledtext.ScrolledText(
            right_card,
            bg="#0D1117",
            fg="#E2E8F0",
            insertbackground=FG_TEXT,
            font=("Consolas", 9),
            relief="flat",
            height=18,
        )
        self.console_text.pack(fill="both", expand=True)
        self.console_text.insert("end", "Készen áll. A meglévő tanítási és kiértékelési adatok betöltődnek a füleken.\n")
        self.console_text.configure(state="disabled")

    # =========================================================================
    # 2. FÜL: ADATKÉSZLET & TISZTÍTÁS
    # =========================================================================
    def _build_dataset_tab(self) -> None:
        # Felső adattisztítási összefoglaló sáv
        top_card = ttk.Frame(self.tab_dataset, style="Card.TFrame", padding=10)
        top_card.pack(fill="x", pady=(0, 8))

        self.cleaning_summary_var = tk.StringVar(value="Adattisztítási riport betöltése...")
        ttk.Label(top_card, text="Adattisztítás & Adatszivárgás-ellenőrzés összefoglaló:", style="Section.TLabel").pack(
            side="left"
        )
        ttk.Button(
            top_card, text="Kiszűrt hibás rekordok megtekintése", style="Secondary.TButton", command=self._show_removed_records
        ).pack(side="right")

        self.cleaning_detail_lbl = ttk.Label(
            self.tab_dataset, textvariable=self.cleaning_summary_var, style="Card.TLabel", padding=(10, 6)
        )
        self.cleaning_detail_lbl.pack(fill="x", pady=(0, 8))

        # Szűrősáv
        flt = ttk.Frame(self.tab_dataset, style="Card.TFrame", padding=8)
        flt.pack(fill="x", pady=(0, 8))

        self.ds_split_var = tk.StringVar(value="Összes")
        self.ds_class_var = tk.StringVar(value="Összes")
        self.ds_bright_var = tk.StringVar(value="Összes")
        self.ds_blur_var = tk.StringVar(value="Összes")
        self.ds_cluster_var = tk.StringVar(value="Összes")

        filter_specs = [
            ("Halmaz:", self.ds_split_var, ["Összes", "train", "val", "test"], 9),
            ("Osztály:", self.ds_class_var, ["Összes"] + CLASS_NAMES, 16),
            ("Fényerő:", self.ds_bright_var, ["Összes", "dark", "normal", "bright_glare", "external"], 12),
            ("Blur:", self.ds_blur_var, ["Összes", "sharp", "mild_blur", "high_blur", "unknown"], 11),
            ("Háttér:", self.ds_cluster_var, ["Összes", "matte_plastic", "piano_black", "digital_lcd", "brushed_metal", "sunlit_cluster", "white_manual", "light_lcd", "colored_badge", "external_photo"], 15),
        ]
        for lbl_txt, var, vals, w in filter_specs:
            ttk.Label(flt, text=lbl_txt, style="Card.TLabel").pack(side="left", padx=(6, 3))
            cb = ttk.Combobox(flt, textvariable=var, values=vals, state="readonly", width=w)
            cb.pack(side="left", padx=(0, 6))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._filter_dataset_table())

        self.ds_count_var = tk.StringVar(value="0 kép")
        ttk.Label(flt, textvariable=self.ds_count_var, style="Muted.TLabel").pack(side="right", padx=8)

        # Fő kétoszlopos elrendezés: bal táblázat, jobb kép + metaadatok
        paned = ttk.PanedWindow(self.tab_dataset, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned, style="Card.TFrame", padding=8)
        paned.add(left, weight=3)

        ds_cols = ("idx", "split", "label", "session", "style", "cluster", "blur", "glare", "luma")
        self.ds_tree = ttk.Treeview(left, columns=ds_cols, show="headings")
        for cid, txt, w in [
            ("idx", "#", 45),
            ("split", "Split", 58),
            ("label", "Osztály", 118),
            ("session", "Session ID", 105),
            ("style", "OEM", 45),
            ("cluster", "Háttér", 105),
            ("blur", "Blur σ", 62),
            ("glare", "Glare", 62),
            ("luma", "Fényerő", 65),
        ]:
            self.ds_tree.heading(cid, text=txt)
            self.ds_tree.column(cid, width=w, anchor="center" if cid not in ("label", "session", "cluster") else "w")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.ds_tree.yview)
        self.ds_tree.configure(yscrollcommand=sb.set)
        self.ds_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.ds_tree.bind("<<TreeviewSelect>>", self._on_dataset_row_select)

        right = ttk.Frame(paned, style="Card.TFrame", padding=12)
        paned.add(right, weight=2)
        ttk.Label(right, text="Kiválasztott kép előnézete és metaadatai", style="Section.TLabel").pack(anchor="w")

        self.ds_preview_label = tk.Label(
            right, text="Válassz egy sort a listából", bg="#0D1117", fg=FG_MUTED, width=32, height=14
        )
        self.ds_preview_label.pack(pady=10)

        self.ds_meta_text = scrolledtext.ScrolledText(
            right, bg="#141821", fg=FG_TEXT, font=("Consolas", 9), height=14, relief="flat"
        )
        self.ds_meta_text.pack(fill="both", expand=True)
        self.ds_meta_text.configure(state="disabled")

    # =========================================================================
    # 3. FÜL: TANÍTÁS RÉSZLETESEN
    # =========================================================================
    def _build_training_tab(self) -> None:
        # Vezérlősáv
        ctrl = ttk.Frame(self.tab_training, style="Card.TFrame", padding=8)
        ctrl.pack(fill="x", pady=(0, 8))

        ttk.Label(ctrl, text="Megtekintett futás / modell:", style="Card.TLabel").pack(side="left", padx=(4, 6))
        self.train_model_var = tk.StringVar(value="")
        self.train_model_cb = ttk.Combobox(ctrl, textvariable=self.train_model_var, state="readonly", width=26)
        self.train_model_cb.pack(side="left", padx=(0, 12))
        self.train_model_cb.bind("<<ComboboxSelected>>", lambda _e: self._update_training_view())

        ttk.Label(ctrl, text="Grafikon mód:", style="Card.TLabel").pack(side="left", padx=(4, 6))
        self.train_plot_mode = tk.StringVar(value="Egyedi modell (4 grafikon)")
        mode_cb = ttk.Combobox(
            ctrl,
            textvariable=self.train_plot_mode,
            values=[
                "Egyedi modell (4 grafikon)",
                "Fő modellek összehasonlítása (Val Loss & Val Acc)",
                "Ablációs kísérlet (AdamW vs SGD vs No-Reg)",
            ],
            state="readonly",
            width=42,
        )
        mode_cb.pack(side="left", padx=(0, 12))
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._update_training_view())

        ttk.Button(
            ctrl, text="Baseline (HOG+HSV) hangolási adatok", style="Secondary.TButton", command=self._show_baseline_popup
        ).pack(side="right", padx=4)

        # Konfiguráció + hiperparaméter szalag
        self.train_cfg_var = tk.StringVar(value="Válassz modellt a tanítási részletek megtekintéséhez.")
        cfg_lbl = tk.Label(
            self.tab_training,
            textvariable=self.train_cfg_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Consolas", 9),
            anchor="w",
            justify="left",
            padx=10,
            pady=7,
        )
        cfg_lbl.pack(fill="x", pady=(0, 8))

        # Fő osztott panel: fent interaktív Matplotlib grafikonok, lent részletes Epoch tábla
        v_pane = ttk.PanedWindow(self.tab_training, orient="vertical")
        v_pane.pack(fill="both", expand=True)

        plot_frame = ttk.Frame(v_pane, style="Card.TFrame", padding=6)
        v_pane.add(plot_frame, weight=3)

        self.train_fig = Figure(figsize=(10.5, 4.4), dpi=100, facecolor=BG_CARD)
        self.train_canvas = FigureCanvasTkAgg(self.train_fig, master=plot_frame)
        self.train_toolbar = NavigationToolbar2Tk(self.train_canvas, plot_frame, pack_toolbar=False)
        self.train_toolbar.update()
        self.train_toolbar.pack(side="bottom", fill="x")
        self.train_canvas.get_tk_widget().pack(fill="both", expand=True)

        tbl_frame = ttk.Frame(v_pane, style="Card.TFrame", padding=8)
        v_pane.add(tbl_frame, weight=2)
        ttk.Label(tbl_frame, text="Epoch-ról epoch-ra rögzített tanítási adatok:", style="Section.TLabel").pack(
            anchor="w", pady=(0, 4)
        )

        ep_cols = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "gap", "lr", "time", "note")
        self.epoch_tree = ttk.Treeview(tbl_frame, columns=ep_cols, show="headings", height=8)
        for cid, txt, w in [
            ("epoch", "Epoch", 55),
            ("train_loss", "Train Loss", 90),
            ("train_acc", "Train Acc", 90),
            ("val_loss", "Val Loss", 90),
            ("val_acc", "Val Acc", 90),
            ("val_f1", "Val Macro-F1", 105),
            ("gap", "Train–Val rés", 95),
            ("lr", "Learning Rate", 105),
            ("time", "Idő (s)", 72),
            ("note", "Megjegyzés", 120),
        ]:
            self.epoch_tree.heading(cid, text=txt)
            self.epoch_tree.column(cid, width=w, anchor="center")
        ep_sb = ttk.Scrollbar(tbl_frame, orient="vertical", command=self.epoch_tree.yview)
        self.epoch_tree.configure(yscrollcommand=ep_sb.set)
        self.epoch_tree.pack(side="left", fill="both", expand=True)
        ep_sb.pack(side="right", fill="y")

    # =========================================================================
    # 4. FÜL: KIÉRTÉKELÉS & HIBAELEMZÉS
    # =========================================================================
    def _build_eval_tab(self) -> None:
        # Felső tábla: összes modell összehasonlítása
        top = ttk.Frame(self.tab_eval, style="Card.TFrame", padding=8)
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text="Független teszthalmaz – Modellek összehasonlító táblázata", style="Section.TLabel").pack(
            anchor="w", pady=(0, 4)
        )

        m_cols = ("name", "acc", "prec", "rec", "f1", "auc", "ms", "size", "params")
        self.eval_models_tree = ttk.Treeview(top, columns=m_cols, show="headings", height=6)
        for cid, txt, w in [
            ("name", "Modell", 230),
            ("acc", "Accuracy", 85),
            ("prec", "Macro Prec.", 90),
            ("rec", "Macro Recall", 95),
            ("f1", "Macro F1", 85),
            ("auc", "ROC-AUC", 85),
            ("ms", "ms / kép", 85),
            ("size", "Méret (MB)", 85),
            ("params", "Paraméterek", 110),
        ]:
            self.eval_models_tree.heading(cid, text=txt)
            self.eval_models_tree.column(cid, width=w, anchor="w" if cid == "name" else "center")
        self.eval_models_tree.pack(fill="x")
        self.eval_models_tree.bind("<<TreeviewSelect>>", self._on_eval_model_select)

        # Alsó osztott rész: bal osztályonkénti metrikák + alcsoportok, jobb interaktív hibaböngésző
        paned = ttk.PanedWindow(self.tab_eval, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned, style="Card.TFrame", padding=8)
        paned.add(left, weight=2)
        self.per_class_title_var = tk.StringVar(value="Osztályonkénti metrikák (válassz modellt fent):")
        ttk.Label(left, textvariable=self.per_class_title_var, style="Section.TLabel").pack(anchor="w", pady=(0, 4))

        pc_cols = ("cls", "prec", "rec", "f1", "sup")
        self.per_class_tree = ttk.Treeview(left, columns=pc_cols, show="headings", height=11)
        for cid, txt, w in [
            ("cls", "Osztály", 130),
            ("prec", "Precision", 75),
            ("rec", "Recall", 75),
            ("f1", "F1-score", 75),
            ("sup", "Support", 65),
        ]:
            self.per_class_tree.heading(cid, text=txt)
            self.per_class_tree.column(cid, width=w, anchor="w" if cid == "cls" else "center")
        self.per_class_tree.pack(fill="both", expand=True)

        ttk.Label(left, text="Alcsoport-teljesítmény és leggyakoribb tévesztések:", style="Muted.TLabel").pack(
            anchor="w", pady=(8, 2)
        )
        self.subgroup_text = scrolledtext.ScrolledText(
            left, bg="#141821", fg=FG_TEXT, font=("Consolas", 9), height=8, relief="flat"
        )
        self.subgroup_text.pack(fill="x")
        self.subgroup_text.configure(state="disabled")

        # Jobb: Interaktív hibaböngésző
        right = ttk.Frame(paned, style="Card.TFrame", padding=8)
        paned.add(right, weight=3)

        r_hdr = ttk.Frame(right, style="Card.TFrame")
        r_hdr.pack(fill="x", pady=(0, 6))
        ttk.Label(r_hdr, text="Teszt predikciók & Hibaelemző", style="Section.TLabel").pack(side="left")
        self.err_filter_var = tk.StringVar(value="Csak hibásak")
        err_cb = ttk.Combobox(
            r_hdr,
            textvariable=self.err_filter_var,
            values=["Csak hibásak", "Bizonytalanok (<85%)", "Összes tesztkép"],
            state="readonly",
            width=20,
        )
        err_cb.pack(side="right")
        err_cb.bind("<<ComboboxSelected>>", lambda _e: self._filter_error_table())

        err_split = ttk.Frame(right, style="Card.TFrame")
        err_split.pack(fill="both", expand=True)

        e_cols = ("idx", "true", "pred", "conf", "blur", "glare")
        self.err_tree = ttk.Treeview(err_split, columns=e_cols, show="headings", height=12)
        for cid, txt, w in [
            ("idx", "#", 40),
            ("true", "Valódi", 105),
            ("pred", "Prediktált", 105),
            ("conf", "Konf.", 55),
            ("blur", "Blur", 52),
            ("glare", "Glare", 52),
        ]:
            self.err_tree.heading(cid, text=txt)
            self.err_tree.column(cid, width=w, anchor="center" if cid not in ("true", "pred") else "w")
        self.err_tree.pack(side="left", fill="both", expand=True)
        self.err_tree.bind("<<TreeviewSelect>>", self._on_error_row_select)

        err_preview = ttk.Frame(err_split, style="Card.TFrame", padding=(10, 0, 0, 0))
        err_preview.pack(side="right", fill="y")
        self.err_img_label = tk.Label(err_preview, text="Válassz tesztképet", bg="#0D1117", fg=FG_MUTED, width=26, height=11)
        self.err_img_label.pack(pady=(0, 6))
        self.err_info_var = tk.StringVar(value="")
        tk.Label(
            err_preview,
            textvariable=self.err_info_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Consolas", 9),
            justify="left",
            wraplength=210,
        ).pack(anchor="w")

    # =========================================================================
    # 5. FÜL: ÁBRÁK & GRAD-CAM GALÉRIA
    # =========================================================================
    def _build_figures_tab(self) -> None:
        paned = ttk.PanedWindow(self.tab_figures, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned, style="Card.TFrame", padding=8)
        paned.add(left, weight=1)
        ttk.Label(left, text="Generált riport-ábrák (reports/figures/)", style="Section.TLabel").pack(
            anchor="w", pady=(0, 6)
        )

        self.fig_listbox = tk.Listbox(
            left,
            bg="#141821",
            fg=FG_TEXT,
            selectbackground=ACCENT_BLUE,
            selectforeground="#FFFFFF",
            font=("Segoe UI", 9),
            relief="flat",
            width=42,
        )
        self.fig_listbox.pack(fill="both", expand=True)
        self.fig_listbox.bind("<<ListboxSelect>>", self._on_figure_select)

        ttk.Button(
            left, text="Megnyitás külső képnézegetőben", style="Secondary.TButton", command=self._open_selected_figure_external
        ).pack(fill="x", pady=(8, 0))

        right = ttk.Frame(paned, style="Card.TFrame", padding=10)
        paned.add(right, weight=3)
        self.fig_title_var = tk.StringVar(value="Válassz egy ábrát a bal oldali listából")
        ttk.Label(right, textvariable=self.fig_title_var, style="Section.TLabel").pack(anchor="w", pady=(0, 6))

        self.fig_view_label = tk.Label(right, bg="#0D1117", fg=FG_MUTED, text="Előnézet")
        self.fig_view_label.pack(fill="both", expand=True)
        self._current_fig_path: Optional[Path] = None

    # =========================================================================
    # 6. FÜL: ÉLŐ KIPRÓBÁLÁS & GRAD-CAM
    # =========================================================================
    def _build_predict_tab(self) -> None:
        top = ttk.Frame(self.tab_predict, style="Card.TFrame", padding=10)
        top.pack(fill="x", pady=(0, 6))

        ttk.Label(top, text="Modell:", style="Card.TLabel").pack(side="left", padx=(0, 6))
        self.pred_model_var = tk.StringVar(value="resnet18_finetuned")
        self.pred_model_cb = ttk.Combobox(
            top,
            textvariable=self.pred_model_var,
            values=["resnet18_finetuned", "mobilenet_v3_small", "custom_cnn", "resnet18_frozen"],
            state="readonly",
            width=22,
        )
        self.pred_model_cb.pack(side="left", padx=(0, 10))
        self.pred_model_cb.bind("<<ComboboxSelected>>", lambda _e: self._rerun_current_prediction())

        ttk.Button(top, text="📂 Saját kép betöltése...", style="Accent.TButton", command=self._predict_open_file).pack(
            side="left", padx=4
        )
        ttk.Button(
            top, text="🎲 Véletlen tesztkép", style="Secondary.TButton", command=self._predict_random_test
        ).pack(side="left", padx=4)
        ttk.Button(
            top, text="💾 Grad-CAM mentése", style="Secondary.TButton", command=self._save_live_gradcam
        ).pack(side="right", padx=4)

        # Finomhangolási sáv saját fotókhoz (Auto-ROI, TTA, Zoom, Saját adatbázisba mentés)
        opts = ttk.Frame(self.tab_predict, style="Card.TFrame", padding=(10, 6))
        opts.pack(fill="x", pady=(0, 8))

        self.pred_auto_roi_var = tk.BooleanVar(value=True)
        self.pred_tta_var = tk.BooleanVar(value=True)
        self.pred_zoom_var = tk.DoubleVar(value=100.0)

        tk.Checkbutton(
            opts,
            text="Automatikus ikon-kivágás (Auto-ROI)",
            variable=self.pred_auto_roi_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            command=self._rerun_current_prediction,
        ).pack(side="left", padx=(0, 12))

        tk.Checkbutton(
            opts,
            text="TTA (6 nézetes finomítás)",
            variable=self.pred_tta_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            command=self._rerun_current_prediction,
        ).pack(side="left", padx=(0, 14))

        ttk.Label(opts, text="Középre vágás (Zoom %):", style="Card.TLabel").pack(side="left", padx=(0, 4))
        self.pred_zoom_lbl = ttk.Label(opts, text="100%", style="Card.TLabel", width=5)
        self.pred_zoom_lbl.pack(side="left")
        zoom_scale = tk.Scale(
            opts,
            from_=100,
            to=35,
            orient="horizontal",
            variable=self.pred_zoom_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            troughcolor=BG_INPUT,
            highlightthickness=0,
            showvalue=False,
            length=150,
            command=self._on_zoom_change,
        )
        zoom_scale.pack(side="left", padx=(4, 14))

        # Aktív tanulás: saját fotó mentése a data/external/<osztaly>/ mappába
        ttk.Button(
            opts, text="➕ Mentés tanítóképként (data/external)", style="Secondary.TButton", command=self._save_to_external_dataset
        ).pack(side="right", padx=(6, 0))
        self.save_ext_cls_var = tk.StringVar(value=CLASS_NAMES[0])
        ttk.Combobox(
            opts, textvariable=self.save_ext_cls_var, values=CLASS_NAMES, state="readonly", width=15
        ).pack(side="right", padx=4)
        ttk.Label(opts, text="Valódi osztály:", style="Muted.TLabel").pack(side="right", padx=(8, 2))

        self._last_gradcam_img: Optional[Image.Image] = None
        self._last_processed_img: Optional[Image.Image] = None
        self._last_pred_path: Optional[Path] = None
        self._last_true_label: Optional[str] = None
        self._cached_pred_model_name: Optional[str] = None
        self._cached_pred_model_mtime: float = 0.0
        self._cached_pred_model = None
        self._cached_pred_model_key: Optional[str] = None
        self._zoom_after_id = None

        # Középső sor: Feldolgozott kép (Auto-ROI / Zoom) | Grad-CAM | Top-5 valószínűség grafikon
        mid = ttk.Frame(self.tab_predict)
        mid.pack(fill="both", expand=True, pady=(0, 10))

        c1 = ttk.Frame(mid, style="Card.TFrame", padding=10)
        c1.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.pred_orig_title = tk.StringVar(value="Bemeneti kép (előfeldolgozva)")
        ttk.Label(c1, textvariable=self.pred_orig_title, style="Section.TLabel").pack(anchor="w")
        self.pred_orig_lbl = tk.Label(c1, bg="#0D1117", fg=FG_MUTED, text="Nincs betöltve", width=34, height=16)
        self.pred_orig_lbl.pack(expand=True, pady=8)

        c2 = ttk.Frame(mid, style="Card.TFrame", padding=10)
        c2.pack(side="left", fill="both", expand=True, padx=6)
        ttk.Label(c2, text="Élő Grad-CAM magyarázat (fókuszterület)", style="Section.TLabel").pack(anchor="w")
        self.pred_cam_lbl = tk.Label(c2, bg="#0D1117", fg=FG_MUTED, text="Nincs betöltve", width=34, height=16)
        self.pred_cam_lbl.pack(expand=True, pady=8)

        c3 = ttk.Frame(mid, style="Card.TFrame", padding=10)
        c3.pack(side="left", fill="both", expand=True, padx=(6, 0))
        ttk.Label(c3, text="Top-5 predikciós valószínűség", style="Section.TLabel").pack(anchor="w")
        self.pred_fig = Figure(figsize=(4.4, 3.2), dpi=95, facecolor=BG_CARD)
        self.pred_canvas = FigureCanvasTkAgg(self.pred_fig, master=c3)
        self.pred_canvas.get_tk_widget().pack(fill="both", expand=True, pady=6)

        # Alsó diagnosztikai kártya
        bot = ttk.Frame(self.tab_predict, style="Card.TFrame", padding=14)
        bot.pack(fill="x")

        b_top = ttk.Frame(bot, style="Card.TFrame")
        b_top.pack(fill="x")
        self.pred_result_title = tk.Label(
            b_top, text="Tölts be egy képet vagy kattints a 'Véletlen tesztkép' gombra!", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 13, "bold")
        )
        self.pred_result_title.pack(side="left")
        self.pred_sev_badge = tk.Label(b_top, text="", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 10, "bold"), padx=10, pady=3)
        self.pred_sev_badge.pack(side="right")

        self.pred_advice_var = tk.StringVar(value="")
        tk.Label(
            bot,
            textvariable=self.pred_advice_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 10),
            wraplength=1280,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

    # =========================================================================
    # ADATBETÖLTÉS ÉS FRISSÍTÉS
    # =========================================================================
    def refresh_all_data(self) -> None:
        """Újratölti az összes JSON/CSV riportot és frissíti mind a 6 fület."""
        self.cleaning_report = self._safe_load_json(METRICS_DIR / "cleaning_report.json")
        self.split_report = self._safe_load_json(METRICS_DIR / "split_report.json")
        self.baseline_summary = self._safe_load_json(METRICS_DIR / "baseline_train_summary.json")
        self.training_summary = self._safe_load_json(METRICS_DIR / "training_summary.json")
        self.eval_report = self._safe_load_json(METRICS_DIR / "test_evaluation_report.json")

        # Összes train_history_*.json betöltése
        self.train_histories = {}
        if METRICS_DIR.exists():
            for p in sorted(METRICS_DIR.glob("train_history_*.json")):
                data = self._safe_load_json(p)
                if data and "run_name" in data:
                    self.train_histories[str(data["run_name"])] = data

        # Adatkészlet CSV-k egyesítése böngészéshez
        dfs = []
        for sp in ("train", "val", "test"):
            p = PROCESSED_DATA_DIR / f"{sp}.csv"
            if p.exists():
                d = pd.read_csv(p)
                d["split"] = sp
                dfs.append(d)
        self.dataset_df = pd.concat(dfs, ignore_index=True) if dfs else None

        # Teszt predikciók betöltése
        self.test_preds_df = None
        if self.eval_report:
            best_run = self.eval_report.get("selected_best_model_by_validation")
            pred_csv = METRICS_DIR / f"test_predictions_{best_run}.csv"
            if pred_csv.exists():
                self.test_preds_df = pd.read_csv(pred_csv)

        self._populate_overview()
        self._populate_dataset_tab()
        self._populate_training_tab()
        self._populate_eval_tab()
        self._populate_figures_tab()

        # Elérhető betanított modellek a 6. fülhöz
        avail_models = [p.stem for p in sorted(MODELS_DIR.glob("*.pt"))] if MODELS_DIR.exists() else []
        if avail_models:
            self.pred_model_cb["values"] = avail_models
            if self.eval_report and self.eval_report.get("selected_best_model_by_validation") in avail_models:
                self.pred_model_var.set(str(self.eval_report["selected_best_model_by_validation"]))
            elif self.pred_model_var.get() not in avail_models:
                self.pred_model_var.set(avail_models[0])

    @staticmethod
    def _safe_load_json(path: Path) -> Optional[dict]:
        if path.exists():
            try:
                return load_json(path)
            except Exception:
                return None
        return None

    def _populate_overview(self) -> None:
        if self.cleaning_report:
            st = self.cleaning_report["cleaning_stats"]
            self.kpi_vars["clean_images"].set(f"{st['kept_clean']} / {st['raw_total']}")
        else:
            self.kpi_vars["clean_images"].set("Nincs adat")

        if self.split_report:
            sp = self.split_report["splits"]
            self.kpi_vars["split_info"].set(f"{sp['train']['count']} / {sp['val']['count']} / {sp['test']['count']}")
        else:
            self.kpi_vars["split_info"].set("Nincs adat")

        if self.eval_report:
            best_run = self.eval_report["selected_best_model_by_validation"]
            best_m = next((m for m in self.eval_report["models"] if m["run_name"] == best_run), None)
            self.kpi_vars["best_model"].set(best_run)
            if best_m:
                self.kpi_vars["test_acc"].set(f"{best_m['test_accuracy'] * 100:.2f}%")
                self.kpi_vars["test_f1"].set(f"{best_m['test_f1_macro'] * 100:.2f}%")
                self.kpi_vars["latency"].set(f"{best_m['inference_ms_per_image']:.2f} ms")
        else:
            self.kpi_vars["best_model"].set("Folyamatban / nincs")
            self.kpi_vars["test_acc"].set("–")
            self.kpi_vars["test_f1"].set("–")
            self.kpi_vars["latency"].set("–")

        # 14 osztály táblázat
        for item in self.overview_cls_tree.get_children():
            self.overview_cls_tree.delete(item)

        counts_by_split = {}
        if self.dataset_df is not None:
            counts_by_split = self.dataset_df.groupby(["label", "split"]).size().to_dict()

        for cls_name in CLASS_NAMES:
            info = DASHBOARD_CLASSES[cls_name]
            self.overview_cls_tree.insert(
                "",
                "end",
                values=(
                    cls_name,
                    info["hu_name"],
                    info["severity"],
                    counts_by_split.get((cls_name, "train"), 0),
                    counts_by_split.get((cls_name, "val"), 0),
                    counts_by_split.get((cls_name, "test"), 0),
                ),
            )

    def _populate_dataset_tab(self) -> None:
        if self.cleaning_report and self.split_report:
            st = self.cleaning_report["cleaning_stats"]
            lk = self.split_report["leakage_checks"]
            self.cleaning_summary_var.set(
                f"Nyers: {st['raw_total']} db  |  Tiszta: {st['kept_clean']} db  |  "
                f"Eltávolítva: {st['total_removed']} (Sérült: {st['removed_corrupted']}, "
                f"Pontos dup.: {st['removed_exact_duplicate']}, Közel-dup. dHash: {st['removed_near_duplicate']}, "
                f"Outlier: {st['removed_outlier_dark_or_bright']}, Kis felbontás: {st['removed_tiny_resolution']})  |  "
                f"Adatszivárgás-teszt: {lk['status']} (0 közös fájl / MD5 / jármű-session)"
            )
        else:
            self.cleaning_summary_var.set("Még nincs generált adathalmaz. Futtasd a pipeline-t az 1. fülön!")
        self._filter_dataset_table()

    def _filter_dataset_table(self) -> None:
        for item in self.ds_tree.get_children():
            self.ds_tree.delete(item)
        if self.dataset_df is None:
            self.ds_count_var.set("0 kép")
            return

        df = self.dataset_df
        if self.ds_split_var.get() != "Összes":
            df = df[df["split"] == self.ds_split_var.get()]
        if self.ds_class_var.get() != "Összes":
            df = df[df["label"] == self.ds_class_var.get()]
        if self.ds_bright_var.get() != "Összes":
            df = df[df["brightness_group"] == self.ds_bright_var.get()]
        if self.ds_blur_var.get() != "Összes":
            df = df[df["blur_group"] == self.ds_blur_var.get()]
        if self.ds_cluster_var.get() != "Összes":
            df = df[df["cluster_type"] == self.ds_cluster_var.get()]

        self._filtered_ds_df = df.reset_index(drop=True)
        limit = 500
        show_df = self._filtered_ds_df.head(limit)
        self.ds_count_var.set(
            f"Találat: {len(self._filtered_ds_df)} kép" + (f" (első {limit} megjelenítve)" if len(self._filtered_ds_df) > limit else "")
        )
        for i, row in show_df.iterrows():
            self.ds_tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    i + 1,
                    row["split"],
                    row["label"],
                    row["vehicle_session_id"],
                    row["style_id"],
                    row["cluster_type"],
                    row["blur_sigma"],
                    row["glare_level"],
                    row["measured_luma_mean"],
                ),
            )

    def _on_dataset_row_select(self, _event) -> None:
        sel = self.ds_tree.selection()
        if not sel or not hasattr(self, "_filtered_ds_df"):
            return
        idx = int(sel[0])
        row = self._filtered_ds_df.iloc[idx]
        img_path = PROCESSED_DATA_DIR / str(row["clean_filepath"])
        if img_path.exists():
            with Image.open(img_path) as im:
                disp = im.convert("RGB").resize((220, 220), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(disp)
            self._img_refs["ds_preview"] = photo
            self.ds_preview_label.configure(image=photo, text="", width=220, height=220)

        info = DASHBOARD_CLASSES.get(str(row["label"]), {})
        txt = (
            f"Fájl:            {row['clean_filepath']}\n"
            f"Halmaz (split):  {row['split'].upper()}\n"
            f"Osztály:         {row['label']}\n"
            f"Magyar név:      {info.get('hu_name', '-')}\n"
            f"Súlyosság:       {info.get('severity', '-')}\n"
            f"Forrás:          {row['source']}\n"
            f"Jármű session:   {row['vehicle_session_id']} (OEM stílus: s{row['style_id']})\n"
            f"Háttértípus:     {row['cluster_type']}\n"
            f"Blur (σ):        {row['blur_sigma']} ({row['blur_group']})\n"
            f"Tükröződés:      {row['glare_level']}\n"
            f"Kitakarás:       {row['occluded']}\n"
            f"Átlagos fényerő: {row['measured_luma_mean']} (szórás: {row['measured_luma_std']})\n"
            f"Élesség (Lapl.): {row['laplacian_sharpness']}\n"
            f"MD5 hash:        {row['md5_hash']}\n"
        )
        self.ds_meta_text.configure(state="normal")
        self.ds_meta_text.delete("1.0", "end")
        self.ds_meta_text.insert("end", txt)
        self.ds_meta_text.configure(state="disabled")

    def _show_removed_records(self) -> None:
        rem_path = PROCESSED_DATA_DIR / "removed_records.csv"
        if not rem_path.exists():
            messagebox.showinfo("Nincs adat", "A removed_records.csv még nem létezik.")
            return
        df = pd.read_csv(rem_path)
        win = tk.Toplevel(self)
        win.title(f"Adattisztítás során eltávolított rekordok ({len(df)} db)")
        win.geometry("760x480")
        win.configure(bg=BG_DARK)
        tree = ttk.Treeview(win, columns=("filepath", "reason"), show="headings")
        tree.heading("filepath", text="Nyers fájl elérési útja")
        tree.heading("reason", text="Eltávolítás oka")
        tree.column("filepath", width=440)
        tree.column("reason", width=260)
        for _, r in df.iterrows():
            tree.insert("", "end", values=(r["filepath"], r["reason"]))
        sb = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        sb.pack(side="right", fill="y", padx=(0, 8), pady=8)

    # =========================================================================
    # 3. FÜL LOGIKA: TANÍTÁS RÉSZLETESEN
    # =========================================================================
    def _populate_training_tab(self) -> None:
        names = list(self.train_histories.keys())
        self.train_model_cb["values"] = names
        if names and self.train_model_var.get() not in names:
            preferred = "resnet18_finetuned" if "resnet18_finetuned" in names else names[0]
            self.train_model_var.set(preferred)
        self._update_training_view()

    def _update_training_view(self) -> None:
        for item in self.epoch_tree.get_children():
            self.epoch_tree.delete(item)
        self.train_fig.clear()

        if not self.train_histories:
            ax = self.train_fig.add_subplot(111)
            _style_dark_axes(ax)
            ax.text(0.5, 0.5, "Még nincs betanított modell.\nIndítsd el a tanítást az 1. fülön!", ha="center", va="center", color=FG_MUTED, fontsize=11)
            self.train_canvas.draw()
            return

        sel_name = self.train_model_var.get()
        data = self.train_histories.get(sel_name)
        if not data:
            return

        cfg = data["config"]
        pinfo = data["param_info"]
        self.train_cfg_var.set(
            f"Modell: {data['run_name']} ({data['model_key']})  |  "
            f"Paraméterek: {pinfo['trainable_params']:,} tanítható / {pinfo['total_params']:,} összes  |  "
            f"Opt: {str(cfg['optimizer']).upper()} (lr={cfg['lr']}, wd={cfg['weight_decay']})  |  "
            f"Batch: {cfg['batch_size']}  |  Aug: {cfg['augment']}  |  Dropout: {cfg['dropout_p']}\n"
            f"Legjobb Epoch: {data['best_epoch']}  |  Best Val Acc: {data['best_val_acc']*100:.2f}%  |  "
            f"Best Val Macro-F1: {data['best_val_f1_macro']*100:.2f}%  |  "
            f"Overfitting rés (Train–Val): {data['overfitting_gap']*100:+.2f}%  |  "
            f"Teljes idő: {data['total_train_time_sec']:.1f} s"
        )

        # Epoch tábla feltöltése a kiválasztott modellhez
        h = data["history"]
        best_ep = int(data["best_epoch"])
        for i in range(len(h["epoch"])):
            ep = int(h["epoch"][i])
            gap = h["train_acc"][i] - h["val_acc"][i]
            note = "★ Legjobb (mentve)" if ep == best_ep else ""
            self.epoch_tree.insert(
                "",
                "end",
                values=(
                    ep,
                    f"{h['train_loss'][i]:.4f}",
                    f"{h['train_acc'][i]*100:.2f}%",
                    f"{h['val_loss'][i]:.4f}",
                    f"{h['val_acc'][i]*100:.2f}%",
                    f"{h['val_f1_macro'][i]*100:.2f}%",
                    f"{gap*100:+.2f}%",
                    f"{h['lr'][i]:.6f}",
                    f"{h['epoch_time_sec'][i]:.1f}",
                    note,
                ),
            )

        mode = self.train_plot_mode.get()
        if mode.startswith("Egyedi"):
            axes = self.train_fig.subplots(2, 2)
            ep_x = h["epoch"]

            # 1. Loss
            ax = axes[0, 0]
            _style_dark_axes(ax)
            ax.plot(ep_x, h["train_loss"], "--o", color="#60A5FA", markersize=4, label="Train Loss")
            ax.plot(ep_x, h["val_loss"], "-o", color="#F59E0B", linewidth=2, markersize=4, label="Val Loss")
            ax.axvline(best_ep, color=ACCENT_GREEN, linestyle=":", alpha=0.8)
            ax.set_title("Veszteség (Cross-Entropy Loss)", fontsize=9.5)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.legend(facecolor=BG_CARD, edgecolor=BORDER_COL, labelcolor=FG_TEXT, fontsize=8)

            # 2. Accuracy
            ax = axes[0, 1]
            _style_dark_axes(ax)
            ax.plot(ep_x, [v * 100 for v in h["train_acc"]], "--o", color="#60A5FA", markersize=4, label="Train Acc (%)")
            ax.plot(ep_x, [v * 100 for v in h["val_acc"]], "-o", color=ACCENT_GREEN, linewidth=2, markersize=4, label="Val Acc (%)")
            ax.axvline(best_ep, color=ACCENT_GREEN, linestyle=":", alpha=0.8)
            ax.set_title("Pontosság (Accuracy %)", fontsize=9.5)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylim(0, 105)
            ax.legend(facecolor=BG_CARD, edgecolor=BORDER_COL, labelcolor=FG_TEXT, fontsize=8)

            # 3. Val Macro-F1
            ax = axes[1, 0]
            _style_dark_axes(ax)
            ax.plot(ep_x, [v * 100 for v in h["val_f1_macro"]], "-s", color="#A78BFA", linewidth=2, markersize=4, label="Val Macro-F1 (%)")
            ax.scatter([best_ep], [data["best_val_f1_macro"] * 100], color=ACCENT_AMBER, s=60, zorder=5, label=f"Best Ep {best_ep}")
            ax.set_title("Validációs Macro-F1 (%)", fontsize=9.5)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylim(0, 105)
            ax.legend(facecolor=BG_CARD, edgecolor=BORDER_COL, labelcolor=FG_TEXT, fontsize=8)

            # 4. LR + Epoch idő
            ax = axes[1, 1]
            _style_dark_axes(ax)
            ax.plot(ep_x, h["lr"], "-^", color="#38BDF8", linewidth=1.8, markersize=4, label="Learning Rate")
            ax.set_title("Tanulási ráta ütemezés (CosineAnnealingLR)", fontsize=9.5)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylabel("LR", fontsize=8)
            ax.legend(facecolor=BG_CARD, edgecolor=BORDER_COL, labelcolor=FG_TEXT, fontsize=8)

        else:
            if "Ablációs" in mode:
                target_keys = [k for k in ("custom_cnn", "ablation_cnn_sgd", "ablation_cnn_no_reg") if k in self.train_histories]
                suptitle = "Ablációs kísérlet: AdamW vs SGD és Regularizáció (Augmentation + Dropout) hatása"
            else:
                target_keys = [k for k in ("custom_cnn", "resnet18_frozen", "resnet18_finetuned", "mobilenet_v3_small") if k in self.train_histories]
                suptitle = "Fő mélytanulási modellek összehasonlítása (Validációs görbék)"

            axes = self.train_fig.subplots(1, 2)
            colors = ["#3B82F6", "#F59E0B", "#22C55E", "#EC4899", "#A78BFA"]
            for idx, k in enumerate(target_keys):
                rh = self.train_histories[k]["history"]
                c = colors[idx % len(colors)]
                axes[0].plot(rh["epoch"], rh["val_loss"], "-o", color=c, lw=2, markersize=3.5, label=f"{k} (val)")
                axes[0].plot(rh["epoch"], rh["train_loss"], "--", color=c, alpha=0.45)
                axes[1].plot(rh["epoch"], [v * 100 for v in rh["val_acc"]], "-o", color=c, lw=2, markersize=3.5, label=f"{k} (val)")
                axes[1].plot(rh["epoch"], [v * 100 for v in rh["train_acc"]], "--", color=c, alpha=0.45)

            for ax in axes:
                _style_dark_axes(ax)
                ax.set_xlabel("Epoch")
                ax.legend(facecolor=BG_CARD, edgecolor=BORDER_COL, labelcolor=FG_TEXT, fontsize=8)
            axes[0].set_title("Loss (szaggatott = train, folytonos = val)")
            axes[1].set_title("Accuracy % (szaggatott = train, folytonos = val)")
            axes[1].set_ylim(0, 105)
            self.train_fig.suptitle(suptitle, color=FG_TEXT, fontsize=10.5)

        self.train_fig.tight_layout()
        self.train_canvas.draw()

    def _show_baseline_popup(self) -> None:
        if not self.baseline_summary:
            messagebox.showinfo("Baseline", "A baseline modell még nem futott le.")
            return
        b = self.baseline_summary
        lines = [
            f"Modell: {b['model_name']}",
            f"Kézi jellemzővektor dimenzió: {b['feature_dim']} (HOG + HSV)",
            f"Legjobb regularizációs C (validáció alapján): {b['best_C']}",
            f"Train Accuracy: {b['train_acc']*100:.2f}%  |  Val Accuracy: {b['val_acc']*100:.2f}%",
            f"Val Macro-F1: {b['val_f1_macro']*100:.2f}%  |  Tanítási idő: {b['training_time_sec']} s",
            "",
            "Validációs hiperparaméter-hangolás (C értékek):",
        ]
        for row in b.get("val_tuning_log", []):
            lines.append(f"  C = {row['C']:<5} -> Val Acc = {row['val_acc']*100:.2f}%, Val Macro-F1 = {row['val_f1_macro']*100:.2f}%")
        messagebox.showinfo("Klasszikus ML Baseline összefoglaló", "\n".join(lines))

    # =========================================================================
    # 4. FÜL LOGIKA: KIÉRTÉKELÉS & HIBAELEMZÉS
    # =========================================================================
    def _populate_eval_tab(self) -> None:
        for item in self.eval_models_tree.get_children():
            self.eval_models_tree.delete(item)
        if not self.eval_report:
            return

        best_run = self.eval_report.get("selected_best_model_by_validation")
        for m in self.eval_report["models"]:
            star = " ★" if m["run_name"] == best_run else ""
            self.eval_models_tree.insert(
                "",
                "end",
                iid=m["run_name"],
                values=(
                    f"{m['display_name']}{star}",
                    f"{m['test_accuracy']*100:.2f}%",
                    f"{m['test_precision_macro']*100:.2f}%",
                    f"{m['test_recall_macro']*100:.2f}%",
                    f"{m['test_f1_macro']*100:.2f}%",
                    f"{m['test_roc_auc_ovr_macro']:.4f}",
                    f"{m['inference_ms_per_image']:.2f}",
                    f"{m['model_size_mb']:.2f}",
                    f"{m['total_params']:,}",
                ),
            )

        if best_run and self.eval_models_tree.exists(best_run):
            self.eval_models_tree.selection_set(best_run)
            self._show_per_class_metrics(best_run)

        # Alcsoport és tévesztési párok szöveges riport
        err = self.eval_report.get("error_analysis", {})
        lines = [
            f"Legjobb modell ({err.get('best_model')}): {err.get('total_errors')} hiba / {err.get('total_test_samples')} tesztkép "
            f"(Hibaarány: {err.get('error_rate', 0)*100:.2f}%)",
            f"Átlagos konfidencia – helyes: {err.get('mean_confidence_correct')} | hibás: {err.get('mean_confidence_errors')}",
            "",
            "Top összetévesztett osztálypárok:",
        ]
        pairs = err.get("top_confused_pairs", [])
        if pairs:
            for p in pairs[:6]:
                lines.append(f"  {p['label']} -> {p['pred_label']} ({p['count']} db)")
        else:
            lines.append("  Nincs tévesztés a teszthalmazon!")

        lines.append("\nAlcsoport-szintű pontosság:")
        for grp_name, grp_dict in err.get("subgroup_performance", {}).items():
            summary_str = ", ".join(f"{k}: {v['accuracy']*100:.1f}% (n={v['count']})" for k, v in grp_dict.items())
            lines.append(f"  [{grp_name}] {summary_str}")

        self.subgroup_text.configure(state="normal")
        self.subgroup_text.delete("1.0", "end")
        self.subgroup_text.insert("end", "\n".join(lines))
        self.subgroup_text.configure(state="disabled")

        self._filter_error_table()

    def _on_eval_model_select(self, _event) -> None:
        sel = self.eval_models_tree.selection()
        if sel:
            self._show_per_class_metrics(sel[0])

    def _show_per_class_metrics(self, run_name: str) -> None:
        for item in self.per_class_tree.get_children():
            self.per_class_tree.delete(item)
        if not self.eval_report:
            return
        m = next((x for x in self.eval_report["models"] if x["run_name"] == run_name), None)
        if not m:
            return
        self.per_class_title_var.set(f"Osztályonkénti metrikák – {m['display_name']}")
        for cls_name in CLASS_NAMES:
            r = m["per_class_report"][cls_name]
            self.per_class_tree.insert(
                "",
                "end",
                values=(cls_name, f"{r['precision']*100:.1f}%", f"{r['recall']*100:.1f}%", f"{r['f1']*100:.1f}%", r["support"]),
            )

    def _filter_error_table(self) -> None:
        for item in self.err_tree.get_children():
            self.err_tree.delete(item)
        if self.test_preds_df is None:
            return
        df = self.test_preds_df
        mode = self.err_filter_var.get()
        if mode == "Csak hibásak":
            df = df[~df["correct"]].sort_values("confidence", ascending=False)
        elif mode == "Bizonytalanok (<85%)":
            df = df[df["confidence"] < 0.85].sort_values("confidence", ascending=True)
        else:
            df = df.sort_values("confidence", ascending=True)

        self._filtered_err_df = df.reset_index(drop=True)
        for i, row in self._filtered_err_df.head(300).iterrows():
            self.err_tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    i + 1,
                    row["label"],
                    row["pred_label"],
                    f"{row['confidence']*100:.1f}%",
                    row["blur_sigma"],
                    row["glare_level"],
                ),
            )

    def _on_error_row_select(self, _event) -> None:
        sel = self.err_tree.selection()
        if not sel or not hasattr(self, "_filtered_err_df"):
            return
        row = self._filtered_err_df.iloc[int(sel[0])]
        img_path = PROCESSED_DATA_DIR / str(row["clean_filepath"])
        if img_path.exists():
            with Image.open(img_path) as im:
                disp = im.convert("RGB").resize((190, 190), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(disp)
            self._img_refs["err_preview"] = photo
            self.err_img_label.configure(image=photo, text="", width=190, height=190)

        status = "HELYES" if bool(row["correct"]) else "HIBÁS PREDIKCIÓ"
        self.err_info_var.set(
            f"Állapot: {status}\n"
            f"Valódi: {row['label']}\n"
            f"Pred: {row['pred_label']}\n"
            f"Konfidencia: {row['confidence']*100:.1f}%\n"
            f"Valódi oszt. p: {row['true_class_prob']*100:.1f}%\n"
            f"Blur σ: {row['blur_sigma']}\n"
            f"Glare: {row['glare_level']}\n"
            f"Kitakarás: {row['occluded']}\n"
            f"Háttér: {row['cluster_type']}"
        )

    # =========================================================================
    # 5. FÜL LOGIKA: ÁBRÁK GALÉRIA
    # =========================================================================
    def _populate_figures_tab(self) -> None:
        self.fig_listbox.delete(0, "end")
        self._fig_paths: List[Path] = []
        if not FIGURES_DIR.exists():
            return
        for p in sorted(FIGURES_DIR.glob("*.png")):
            self._fig_paths.append(p)
            desc = FIGURE_DESCRIPTIONS.get(p.name, p.name)
            self.fig_listbox.insert("end", f"{p.name}  –  {desc}")
        if self._fig_paths:
            self.fig_listbox.selection_set(0)
            self._display_figure(self._fig_paths[0])

    def _on_figure_select(self, _event) -> None:
        sel = self.fig_listbox.curselection()
        if sel:
            self._display_figure(self._fig_paths[sel[0]])

    def _display_figure(self, path: Path) -> None:
        self._current_fig_path = path
        self.fig_title_var.set(f"{path.name}  —  {FIGURE_DESCRIPTIONS.get(path.name, '')}")
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            max_w, max_h = 860, 640
            ratio = min(max_w / rgb.width, max_h / rgb.height, 1.0)
            new_size = (max(1, int(rgb.width * ratio)), max(1, int(rgb.height * ratio)))
            resized = rgb.resize(new_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(resized)
        self._img_refs["fig_view"] = photo
        self.fig_view_label.configure(image=photo, text="")

    def _open_selected_figure_external(self) -> None:
        if self._current_fig_path and self._current_fig_path.exists():
            os.startfile(str(self._current_fig_path))

    # =========================================================================
    # 6. FÜL LOGIKA: ÉLŐ PREDIKCIÓ & GRAD-CAM
    # =========================================================================
    def _predict_open_file(self) -> None:
        fpath = filedialog.askopenfilename(
            title="Válassz egy műszerfal-jelzés képet",
            filetypes=[("Képfájlok", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Minden fájl", "*.*")],
        )
        if fpath:
            self.pred_zoom_var.set(100.0)
            self.pred_zoom_lbl.configure(text="100%")
            self._run_live_prediction(Path(fpath), true_label=None)

    def _predict_random_test(self) -> None:
        test_csv = PROCESSED_DATA_DIR / "test.csv"
        if not test_csv.exists():
            messagebox.showwarning("Hiányzó teszthalmaz", "Előbb futtasd az adatkészlet generálást!")
            return
        df = pd.read_csv(test_csv)
        row = df.iloc[random.randint(0, len(df) - 1)]
        self.pred_zoom_var.set(100.0)
        self.pred_zoom_lbl.configure(text="100%")
        self._run_live_prediction(PROCESSED_DATA_DIR / str(row["clean_filepath"]), true_label=str(row["label"]))

    def _on_zoom_change(self, val_str: str) -> None:
        self.pred_zoom_lbl.configure(text=f"{int(float(val_str))}%")
        if self._zoom_after_id is not None:
            self.after_cancel(self._zoom_after_id)
        self._zoom_after_id = self.after(180, self._rerun_current_prediction)

    def _rerun_current_prediction(self) -> None:
        self._zoom_after_id = None
        if self._last_pred_path is not None and self._last_pred_path.exists():
            self._run_live_prediction(self._last_pred_path, true_label=self._last_true_label)

    def _get_or_load_pred_model(self, model_run: str):
        import torch
        from src.models import build_model

        ckpt_path = MODELS_DIR / f"{model_run}.pt"
        mtime = ckpt_path.stat().st_mtime
        if (
            self._cached_pred_model is not None
            and self._cached_pred_model_name == model_run
            and self._cached_pred_model_mtime == mtime
        ):
            return self._cached_pred_model, self._cached_pred_model_key, get_device()

        device = get_device()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_key = ckpt["model_key"]
        dropout_p = ckpt["config"].get("dropout_p", 0.3)

        model = build_model(model_key, dropout_p=dropout_p)
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        model.eval()

        self._cached_pred_model = model
        self._cached_pred_model_name = model_run
        self._cached_pred_model_mtime = mtime
        self._cached_pred_model_key = model_key
        return model, model_key, device

    def _run_live_prediction(self, img_path: Path, true_label: Optional[str]) -> None:
        model_run = self.pred_model_var.get()
        ckpt_path = MODELS_DIR / f"{model_run}.pt"
        if not ckpt_path.exists():
            messagebox.showwarning("Hiányzó modell", f"A(z) {model_run}.pt modell még nincs betanítva!")
            return

        self._last_pred_path = img_path
        self._last_true_label = true_label

        try:
            from src.dataset_torch import get_transforms
            from src.inference_utils import load_image_smart_rgb, predict_with_tta
            from src.interpretability import GradCAM, overlay_gradcam
            from src.models import get_target_gradcam_layer

            model, model_key, device = self._get_or_load_pred_model(model_run)
            _, eval_tf = get_transforms(img_size=IMG_SIZE, augment=False)

            rgb_pil = load_image_smart_rgb(img_path)
            use_roi = bool(self.pred_auto_roi_var.get())
            use_tta = bool(self.pred_tta_var.get())
            zoom_frac = float(self.pred_zoom_var.get()) / 100.0

            probs, processed_pil, roi_applied = predict_with_tta(
                model=model,
                pil_rgb=rgb_pil,
                eval_tf=eval_tf,
                device=device,
                img_size=IMG_SIZE,
                use_auto_roi=use_roi,
                use_tta=use_tta,
                zoom_fraction=zoom_frac,
            )
            self._last_processed_img = processed_pil

            top5_idx = np.argsort(probs)[::-1][:5]
            best_idx = int(top5_idx[0])
            best_cls = CLASS_NAMES[best_idx]
            best_prob = float(probs[best_idx])
            self.save_ext_cls_var.set(best_cls)

            # Élő Grad-CAM az előfeldolgozott (kivágott/négyzetesített) képen
            target_layer = get_target_gradcam_layer(model, model_key)
            gcam = GradCAM(model, target_layer)
            try:
                inp = eval_tf(processed_pil).unsqueeze(0).to(device)
                cam, _, _ = gcam.generate(inp, class_idx=best_idx)
            finally:
                gcam.close()

            blended = overlay_gradcam(np.asarray(processed_pil, dtype=np.uint8), cam, alpha=0.45)
            cam_pil = Image.fromarray(blended)
            self._last_gradcam_img = cam_pil

            roi_tag = "Auto-ROI aktív" if roi_applied else "Teljes négyzet"
            self.pred_orig_title.set(f"Előfeldolgozott bemenet ({roi_tag}, Zoom {int(zoom_frac*100)}%)")

            p_orig = ImageTk.PhotoImage(processed_pil.resize((240, 240), Image.Resampling.LANCZOS))
            p_cam = ImageTk.PhotoImage(cam_pil.resize((240, 240), Image.Resampling.LANCZOS))
            self._img_refs["live_orig"] = p_orig
            self._img_refs["live_cam"] = p_cam
            self.pred_orig_lbl.configure(image=p_orig, text="", width=240, height=240)
            self.pred_cam_lbl.configure(image=p_cam, text="", width=240, height=240)

            # Top-5 sávdiagram
            self.pred_fig.clear()
            ax = self.pred_fig.add_subplot(111)
            _style_dark_axes(ax)
            labels = [CLASS_NAMES[int(i)] for i in top5_idx][::-1]
            vals = [float(probs[int(i)]) * 100 for i in top5_idx][::-1]
            bar_cols = [ACCENT_BLUE] * 4 + [ACCENT_GREEN]
            bars = ax.barh(labels, vals, color=bar_cols)
            ax.set_xlim(0, 114)
            ax.set_xlabel("Valószínűség (%)")
            for bar, v in zip(bars, vals):
                ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", color=FG_TEXT, fontsize=8.5)
            self.pred_fig.tight_layout()
            self.pred_canvas.draw()

            # Diagnosztikai sáv
            info = DASHBOARD_CLASSES[best_cls]
            gt_txt = ""
            if true_label is not None:
                ok_str = "✔ HELYES" if true_label == best_cls else f"✘ VALÓDI: {true_label}"
                gt_txt = f"   [{ok_str}]"
            tta_txt = " | TTA 6x" if use_tta else ""
            self.pred_result_title.configure(
                text=f"{info['hu_name']} ({best_cls}) — {best_prob*100:.1f}%{tta_txt}{gt_txt}"
            )
            sev_col = _severity_color(info["severity"])
            self.pred_sev_badge.configure(text=f"  {info['severity']}  ", bg=sev_col, fg="#FFFFFF")

            warn_prefix = ""
            if best_prob < 0.70:
                warn_prefix = "⚠ ALACSONY KONFIDENCIA (<70%): Próbáld a Zoom csúszkával ráközelíteni az ikonra, vagy kapcsold ki/be az Auto-ROI-t!\n"
            self.pred_advice_var.set(f"{warn_prefix}Sofőrtanács: {info['advice']}  (Kép: {img_path.name})")
        except Exception as exc:
            messagebox.showerror("Predikciós hiba", f"Hiba történt a predikció során:\n{exc}")

    def _save_to_external_dataset(self) -> None:
        if self._last_processed_img is None:
            messagebox.showinfo("Nincs kép", "Előbb tölts be egy saját képet!")
            return
        cls_name = self.save_ext_cls_var.get()
        dst_dir = EXTERNAL_DATA_DIR / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(dst_dir.glob("*.png")))
        out_path = dst_dir / f"user_photo_{cls_name}_{existing:04d}.png"
        self._last_processed_img.save(out_path, format="PNG")
        messagebox.showinfo(
            "Elmentve a saját adatkészletbe",
            f"A kivágott saját kép elmentve ide:\n{out_path}\n\n"
            "A következő teljes újratanításkor a modell ezt a valós fotót is megtanulja!",
        )

    def _save_live_gradcam(self) -> None:
        if self._last_gradcam_img is None:
            messagebox.showinfo("Grad-CAM", "Előbb futtass egy élő predikciót!")
            return
        out = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG kép", "*.png")])
        if out:
            self._last_gradcam_img.save(out)
            messagebox.showinfo("Mentve", f"Grad-CAM elmentve: {out}")

    # =========================================================================
    # HÁTTÉRFOLYAMATOK (PIPELINE FUTTATÁS A GUI-BÓL)
    # =========================================================================
    def _run_background_cmd(self, cmd: List[str], label: str) -> None:
        if self._running_process is not None:
            messagebox.showwarning("Folyamatban", "Már fut egy háttérfolyamat. Várd meg vagy állítsd le!")
            return

        self._append_console(f"\n>>> Indítás: {label}\n")
        self.status_badge.configure(text="  Futás folyamatban...  ", fg=ACCENT_AMBER)
        for b in self._pipeline_buttons:
            b.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        def worker() -> None:
            env = os.environ.copy()
            env.pop("DASHBOARD_GUI", None)
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                self._running_process = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._log_queue.put(line)
                rc = proc.wait()
                self._log_queue.put(f"\n<<< Befejezve (kilépési kód: {rc})\n")
            except Exception as exc:
                self._log_queue.put(f"\n[HIBA] {exc}\n")
            finally:
                self._running_process = None
                self._log_queue.put("__DONE__")

        threading.Thread(target=worker, daemon=True).start()

    def _stop_running_cmd(self) -> None:
        self._cleanup_process()
        self._log_queue.put("\n[Felhasználó által leállítva]\n")

    def _cleanup_process(self) -> None:
        """Azonnal leállítja a futó alfolyamatot, hogy bezárás után ne maradjon háttérfolyamat."""
        proc = self._running_process
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._running_process = None

    def _on_close(self) -> None:
        self._cleanup_process()
        self.destroy()

    def _append_console(self, text: str) -> None:
        self.console_text.configure(state="normal")
        self.console_text.insert("end", text)
        self.console_text.see("end")
        self.console_text.configure(state="disabled")

    def _poll_log_queue(self) -> None:
        try:
            while True:
                msg = self._log_queue.get_nowait()
                if msg == "__DONE__":
                    self.status_badge.configure(text="  Készen áll  ", fg=ACCENT_GREEN)
                    for b in self._pipeline_buttons:
                        b.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    self.refresh_all_data()
                else:
                    self._append_console(msg)
                    if "[Train] ===" in msg or "[Evaluate]" in msg or "[Interpretability] Kész" in msg:
                        self.refresh_all_data()
        except queue.Empty:
            pass
        self.after(150, self._poll_log_queue)


def main() -> None:
    app = DashboardProjectGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
