# Műszerfalon felvillanó jelzések azonosítása (Deep Learning Projekt)

Komplett, reprodukálható mélytanulási projekt gépjárművek műszerfalán megjelenő szabványos (**ISO 2575**) visszajelző jelzések automatikus felismerésére, súlyossági besorolására és magyar nyelvű sofőrtanácsadásra – **AMD Radeon (DirectML) / NVIDIA CUDA / CPU** támogatással és PyCharmból egy kattintással indítható **6 füles asztali GUI-val**.

![Modellek összehasonlítása a független teszthalmazon](reports/figures/08_model_comparison_test.png)

---

## Fő eredmények (független teszthalmaz, n = 1 104, 8 vizuális domain)

A projekt 5 eltérő modellt hasonlít össze egy **4 789 tiszta képből álló, 8 vizuális domainre és 8 OEM stílusra kiterjedő** (sötét műszerfalak, digitális LCD, fehér kézikönyv, színes jelvény) adathalmazon, csoport-tudatos (`vehicle_session_id`), garantáltan adatszivárgás-mentes felosztással (**AMD Radeon RX 7800 XT 16 GB** GPU-n tanítva):

| Modell | Típus | Összes param. | Test Accuracy | Test Macro-F1 | ROC-AUC (OvR) | Sebesség (ms/kép) | Méret (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline (HOG + HSV + LogReg)** | Klasszikus ML | 8 540 | 51,27% | 51,19% | 0,8996 | 1,28 ms | 0,05 MB |
| **Saját CNN (`DashboardCNN`)** | Mélytanulás (nulláról) | 341 550 | 41,58%* | 39,86% | 0,8793 | 0,33 ms | 1,31 MB |
| **ResNet18 (`frozen`)** | Transfer Learning (Feature Extr.) | 11 183 694 | 87,95% | 87,81% | 0,9928 | 0,47 ms | 42,74 MB |
| **MobileNetV3-Small (`finetuned`)** | Transfer Learning (Mobil/Edge) | 1 532 206 | **99,91%** | **99,91%** | **1,0000** | 2,86 ms | **5,96 MB** |
| **ResNet18 (`finetuned`) ★** | Transfer Learning (Fine-Tuning) | 11 183 694 | **100,00%** | **100,00%** | **1,0000** | **0,46 ms** | 42,74 MB |

*\*A kis kapacitású `DashboardCNN` az erős multi-domain augmentáció mellett alultanult (lásd a regularizációs ablációs vizsgálatot: augmentáció nélkül 83,84% Val Acc), ami jól bizonyítja a transfer learning előnyét változatos, többdomaines feladatokon.*

### Interpretálhatóság (Grad-CAM & t-SNE)

| Grad-CAM magyarázhatóság (`resnet18_finetuned`) | t-SNE jellemzőtér a teszthalmazon (14 osztály) |
|---|---|
| ![Grad-CAM helyes predikciók](reports/figures/13_gradcam_correct_examples.png) | ![t-SNE embedding](reports/figures/15_embedding_tsne.png) |

---

## Projektstruktúra

```
Projekt/
├── gui.py                         # PyCharmból indítható 6 füles asztali GUI (élő Grad-CAM, Auto-ROI, Zoom)
├── run_all.py                     # Teljes end-to-end reprodukálható pipeline futtató
├── predict.py                     # Parancssori (CLI) predikció Auto-ROI + 6× TTA + Grad-CAM mentéssel
├── requirements.txt               # Reprodukálható Python csomagok (torch-directml támogatással)
├── docs/
│   ├── projekt_dokumentacio.md    # Mind a 12 egyetemi követelményt lefedő szakmai dokumentáció (Markdown)
│   └── projekt_dokumentacio.docx  # Beadásra kész, ábrákkal és táblázatokkal formázott Word dokumentáció
├── notebooks/
│   └── teljes_projekt.ipynb       # Interaktív Jupyter / Google Colab notebook
├── src/
│   ├── config.py                  # 14 ISO 2575 osztály, magyar megnevezés, súlyosság, sofőrtanácsok
│   ├── utils.py                   # Reprodukálhatóság (seed=42), AMD DirectML / CUDA / CPU kezelés
│   ├── icons.py                   # Parametrikus ISO 2575 vektoros piktogram renderelő (8 OEM stílus)
│   ├── dataset_generator.py       # 8-domaines műszerfal-generátor + saját/külső fotó integráció
│   ├── data_cleaning.py           # Sérült fájlok, MD5 és dHash duplikációk, outlierek szűrése + EDA
│   ├── data_split.py              # Csoport-tudatos (vehicle_session_id) felosztás + adatszivárgás-teszt
│   ├── dataset_torch.py           # PyTorch Dataset (RAM előbetöltés) + train-only alakzat-augmentáció
│   ├── baseline_model.py          # Klasszikus ML baseline (610 dimenziós HOG + HSV + LogisticRegression)
│   ├── models.py                  # DashboardCNN, ResNet18 (Frozen & Fine-Tuned), MobileNetV3-Small
│   ├── train.py                   # Tanítási ciklus, CosineAnnealingLR, Early Stopping, ablációs kísérletek
│   ├── evaluate.py                # Teszthalmaz kiértékelés, ROC/AUC, konfúziós mátrix, alcsoport-hibaelemzés
│   ├── interpretability.py        # Saját PyTorch Grad-CAM hook implementáció + t-SNE vizualizáció
│   ├── inference_utils.py         # EXIF, RGBA átlátszóság, Auto-ROI ikon-kivágás és 6× TTA inferencia
│   └── build_docx_report.py       # Word (.docx) dokumentáció generátor
├── data/
│   └── external/                  # Saját okostelefonos fotók / Kaggle képek mappája
└── reports/
    ├── figures/                   # 16 automatikusan generált ábra (EDA, görbék, CM, ROC, Grad-CAM, t-SNE)
    └── metrics/                   # JSON és CSV mérési riportok, epoch-onkénti tanítási naplók
```

---

## Telepítés és futtatás

### 1. Környezet létrehozása (Python 3.11)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Windows + AMD Radeon GPU esetén a `torch-directml` automatikusan aktiválja a DirectX 12 GPU gyorsítást; NVIDIA GPU esetén a szabványos CUDA PyTorch használható.)*

### 2. Asztali GUI indítása (PyCharm vagy terminál)
```powershell
python gui.py
```
A **6 füles GUI** funkciói:
1. **Áttekintés & Pipeline:** KPI-k, 14 osztály táblázata, egykattintásos GPU újratanítás (kizárólag az alkalmazás futása közben aktív, bezáráskor minden alfolyamat leáll).
2. **Adatkészlet & Tisztítás:** Tisztítási statisztikák, kiszűrt hibás rekordok, szűrhető képböngésző (halmaz, osztály, háttér, elmosódás, fényerő).
3. **Tanítás Részletesen:** Interaktív Matplotlib tanulási görbék (zoom/pan), epoch-ról epoch-ra táblázat, fő modellek és ablációs kísérletek összehasonlítása.
4. **Kiértékelés & Hibaelemzés:** Összehasonlító táblázat, osztályonkénti metrikák, alcsoportos bontás és kattintható teszt-hibaböngésző.
5. **Ábrák & Grad-CAM Galéria:** Mind a 16 riport-ábra nagy felbontású nézegetővel.
6. **Élő Kipróbálás:** Saját fotó vagy véletlen tesztkép felismerése **Auto-ROI**, **6× TTA**, **Zoom csúszka**, élő **Grad-CAM hőtérkép**, Top-5 diagram, súlyossági jelvény és **„Mentés saját tanítóképként (`data/external`)”** aktív tanulási funkcióval.

### 3. Parancssori futtatás
```powershell
# Teljes reprodukálható pipeline futtatása elölről
python run_all.py

# Egyetlen saját műszerfal-fotó azonosítása + Grad-CAM mentése
python predict.py --image sajat_foto.jpg --model resnet18_finetuned --gradcam gradcam_out.png
```

---

## Felismert 14 szabványos (ISO 2575) műszerfal-jelzés

| Osztály ID | Magyar megnevezés | Súlyosság |
|---|---|---|
| `oil_pressure` | Alacsony olajnyomás | Kritikus (Piros) |
| `battery_charge` | Akkumulátor / Töltésrendszer hiba | Kritikus (Piros) |
| `brake_system` | Fékrendszer / Kézifék figyelmeztetés | Kritikus (Piros) |
| `airbag_srs` | Légzsák (SRS) rendszer hiba | Kritikus (Piros) |
| `coolant_temp` | Hűtőfolyadék túlmelegedés | Kritikus (Piros) |
| `seatbelt` | Biztonsági öv nincs becsatolva | Kritikus (Piros) |
| `door_open` | Nyitott ajtó | Kritikus (Piros) |
| `check_engine` | Motorhiba (Check Engine / MIL) | Figyelmeztető (Sárga) |
| `abs_warning` | ABS (Blokkolásgátló) hiba | Figyelmeztető (Sárga) |
| `tpms_tire` | Alacsony guminyomás (TPMS) | Figyelmeztető (Sárga) |
| `esp_traction` | Menetstabilizáló (ESP / Kipörgésgátló) | Figyelmeztető (Sárga) |
| `low_fuel` | Alacsony üzemanyagszint | Figyelmeztető (Sárga) |
| `high_beam` | Távolsági fényszóró aktív | Tájékoztató (Kék) |
| `fog_light` | Ködlámpa aktív | Tájékoztató (Zöld/Sárga) |

---

## Részletes szakmai dokumentáció

- Markdown verzió (GitHubon közvetlenül olvasható, beágyazott ábrákkal): **[docs/projekt_dokumentacio.md](docs/projekt_dokumentacio.md)**
- Beadásra kész Word dokumentum: **[docs/projekt_dokumentacio.docx](docs/projekt_dokumentacio.docx)**
