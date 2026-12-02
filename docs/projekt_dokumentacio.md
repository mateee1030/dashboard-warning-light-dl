# Műszerfalon felvillanó jelzések azonosítása mélytanulási módszerekkel

**Komplett féléves mélytanulási projektdokumentáció**  
*(A féléves követelményrendszer mind a 12 értékelési pontja alapján, valódi kísérleti eredményekkel és ábrákkal)*

---

## 1. Problémaválasztás

### 1.1. A megoldandó probléma
A gépjárművek műszerfalán több tucat szabványos (**ISO 2575**) visszajelző ikon jelenhet meg. Kezdő járművezetők, bérautót használók vagy hirtelen fellépő műszaki hiba esetén stresszhelyzetben lévő sofőrök számára gyakran nem egyértelmű egy felvillanó piktogram jelentése és sürgőssége – például az, hogy **azonnal le kell-e állítani a motort** (*Alacsony olajnyomás*, *Hűtőfolyadék túlmelegedés*), vagy **óvatosan el lehet-e jutni a legközelebbi szervizig** (*ABS hiba*, *Check Engine*).

### 1.2. Bemenet és elvárt kimenet
- **Bemenet:** Egyetlen, a műszerfal visszajelző ikonjáról készült RGB kép (okostelefonos fotó, digitális óracsoport-kivágás vagy kézikönyvi piktogram), amelyet az előfeldolgozó pipeline képarány-megtartó módon `160×160×3` méretre alakít.
- **Elvárt kimenet:**
  1. Valószínűség-eloszlás (Softmax) a **14 szabványos műszerfal-jelzés osztály** felett.
  2. A legvalószínűbb osztály **magyar megnevezése**, **súlyossági kategóriája** (*Kritikus – Piros*, *Figyelmeztető – Sárga*, *Tájékoztató – Kék/Zöld*) és konkrét **magyar nyelvű sofőrtanács**.
  3. **Biztonsági konfidencia-jelzés:** `70%` alatti bizonyosságnál automatikus figyelmeztetés a felhasználó számára.
  4. **Vizuális magyarázat (Grad-CAM hőtérkép):** megmutatja, a kép mely pixeleire alapozta döntését a neurális hálózat.

### 1.3. Gyakorlati jelentőség
- Okostelefonos sofőr-asszisztens alkalmazások („fotózd le a műszerfalat, megmondom, mi világít és mit tegyél”).
- Autókölcsönzők, flottakezelők és közúti segélyszolgálatok automatizált hibabesorolása.
- Biztonságkritikus terület: a piros visszajelzők félreértelmezése súlyos motorkárosodáshoz vagy balesetveszélyhez vezethet.

### 1.4. Probléma típusa, adatforrások és siker-mérőszámok
- **Feladat típusa:** Többosztályos képosztályozás (*Multi-class Image Classification*, 14 osztály).
- **Adatforrások:** Saját fejlesztésű, fizikailag valósághű, 8 vizuális domainre és 8 OEM stílusra kiterjedő ISO 2575 műszerfal-generátor + külső/saját okostelefonos fotók integrációja (`data/external/`).
- **Siker-mérőszámok:**
  - Elsődleges: **Macro F1-score** (minden osztályt egyenlő súllyal értékel) és **Accuracy**.
  - Részletes elemzéshez: osztályonkénti **Precision / Recall**, **Multi-class ROC-AUC (One-vs-Rest)**, **Konfúziós mátrix**, valamint a mobil/fedélzeti futtathatósághoz **inferencia-idő (ms/kép)** és **modellméret (MB)**.

---

## 2. Saját dataset kialakítása

### 2.1. Hibrid, multi-domain adatkészlet felépítése
A projekt során **két fejlesztési iteráción** ment keresztül az adathalmaz (`src/icons.py`, `src/dataset_generator.py`):
- **1. iteráció (sötét műszerfal prototípus, 128×128, 3 417 tiszta kép):** Csak 5 sötét műszerfal-hátteret és LED fényudvart tartalmazott. A saját teszthalmazon a finomhangolt modellek elérték a 99,8%-os pontosságot, azonban **valós saját képek és világos/kézikönyvi ikonok feltöltésekor erős domain shift (Sim-to-Real rés)** mutatkozott.
- **2. iteráció (Multi-Domain adathalmaz, 160×160, 5 098 nyers / 4 789 tiszta kép):** A valós általánosítás javítására a generátort **8 vizuális domainre** és **8 eltérő OEM stílusra** bővítettük:
  - **5 sötét műszerfal-háttér:** `matte_plastic` (matt műanyag), `piano_black` (fényes zongoralakk), `digital_lcd` (pixelrácsos OLED/LCD, éles bloom-mentes és enyhén világító változatokkal), `brushed_metal` (szálcsiszolt fém), `sunlit_cluster` (napsütötte, alacsony kontrasztú óracsoport).
  - **2 világos/fehér háttér:** `white_manual` (kézikönyv / internetes piktogram), `light_lcd` (nappali módú világos műszerfal).
  - **1 színes jelvény:** `colored_badge` (kerek vagy lekerekített négyzet piros/sárga/kék/zöld jelvény fehér vagy fekete szimbólummal).
  - **8 OEM formai stílusvariáns:** kitöltött vs. körvonalas piktogram, eltérő vonalvastagság, vízszintes tükrözés (pl. olajoskanna, motorblokk, fényszóró), szemből ÉS oldalnézetből rajzolt biztonsági öv, `(!)` és `(P)` fékikon, `CHECK` felirat és villám motívum, felcserélt akkumulátor-pólusok.
  - **Valós kamera- és optikai torzítások:** 2-lépcsős LED bloom, elforgatás (±18°), perspektivikus trapéz-torzulás, eltolás és skálázás (`0,46–0,96`), plexi tükröződés (`glare_level`), fókusz-/mozgáselmosódás (`blur_sigma`), részleges kitakarás (`occluded`), fehéregyensúly-eltolódás, ISO zaj és JPEG tömörítés.
- **Külső / saját képek támogatása:** A `data/external/<osztaly_nev>/` mappába (vagy közvetlenül a `gui.py` 6. füléről egy kattintással) elmentett saját okostelefonos fotók automatikusan beolvasásra, képarány-megtartó négyzetesítésre és `source="external"` jelöléssel az adathalmazba integrálásra kerülnek.

### 2.2. Adatstruktúra és korlátozások
- **Nyers adatmennyiség:** **5 098 kép** (14 osztály × 350 alap kép = 4 900 tiszta alap + 198 szimulált valós adatgyűjtési hiba az adattisztító pipeline valós ellenőrzéséhez).
- **Csoportazonosító:** A generálás **35 független jármű-munkamenetet (`vehicle_session_id`)** szimulál, hogy a későbbi train/val/test felosztás során azonos jármű képei soha ne kerülhessenek különböző halmazokba.
- **Felhasználási korlátozások:** A generált adatkészlet szabadon felhasználható (saját kód, ISO 2575 piktogram-szabvány alapján). Egyedi, nem szabványos gyártói szöveges figyelmeztetésekhez (pl. „Check Coolant Level”) vagy teljes műszerfalon egyszerre több világító jelzéshez további valós fotók és objektumdetektáló (pl. YOLO) architektúra szükséges.

![Mintaképek mind a 14 osztályból](../reports/figures/03_dataset_samples.png)

---

## 3. Adattisztítás és adatelőkészítés

A `src/data_cleaning.py` modul determinisztikus, képszintű minőségellenőrzést hajt végre (adatszivárgás nélkül, a felosztást megelőzően):

| Tisztítási lépés | Módszer / Kritérium | Eltávolított képek |
|---|---|---:|
| Nyers adathalmaz összesen | `data/raw/raw_metadata.csv` | **5 098** |
| 1. Érvénytelen címke | 14 ISO 2575 osztály ellen | 0 |
| 2. Sérült / olvashatatlan fájl | PIL dekódolási teszt | 10 |
| 3. Túl kicsi felbontás | `< 32×32 px` hibás thumbnail | 8 |
| 4. Pontos duplikáció | MD5 kriptográfiai hash egyezés | 96 |
| 5. Közel-duplikáció | 64 bites perceptuális dHash (Hamming-távolság ≤ 3) | 111 |
| 6. Extrém fényerő / kontraszt outlier | `mean < 6` vagy `mean > 252` vagy `std < 6` (kikapcsolt / kiégett) | 84 |
| **Összesen eltávolítva** | Naplózva: `data/processed/removed_records.csv` | **309** |
| **Tisztított végső adathalmaz** | Egységes `160×160` RGB PNG (`data/processed/images/`) | **4 789** |

Minden tisztított osztály kiegyensúlyozott: **333–346 kép/osztály** (minimális eltérés az osztályonkénti közel-duplikációk és extrém outlierek eltávolítása miatt).

![Adattisztítás összefoglaló](../reports/figures/01_cleaning_summary.png)
![Tisztított adathalmaz osztályeloszlása](../reports/figures/02_class_distribution.png)
![Fényerő, élesség és háttértípus eloszlások](../reports/figures/04_eda_quality_distributions.png)

### Adatelőkészítés és adatszivárgás elkerülése
- **Alakzat-központú Data Augmentation kizárólag a `train` halmazon (`src/dataset_torch.py`):** `RandomResizedCrop(scale=0.68–1.0)`, `RandomAffine(±20°, translate=10%, scale=0.85–1.14, shear=8°)`, `RandomPerspective(p=0.35)`, `ColorJitter(0.35)`, `RandomGrayscale(p=0.18)`, `RandomInvert(p=0.12)`, `GaussianBlur(p=0.25)`, `RandomErasing(p=0.15)`.
- A `val` és `test` halmazok kizárólag determinisztikus átméretezést (`160×160`) és ImageNet-normalizálást (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) kapnak.
- A klasszikus baseline `StandardScaler` illesztése (`fit`) szigorúan csak a `train` halmazon történik (`sklearn.pipeline.Pipeline`).
- Valós saját képek betöltéséhez (`src/inference_utils.py`): EXIF tájolás javítása, RGBA átlátszóság intelligens kompozitálása (sötét ikon fehérre, világos ikon sötétre), képarány-megtartó négyzetesítés (`pad_to_square`), automatikus ikon-kivágás (`auto_crop_icon`) és 6-nézetes **Test-Time Augmentation (TTA)**.

---

## 4. Train / Validation / Test felosztás

### Felosztási stratégia indoklása
Mivel egy valós alkalmazásban ugyanarról a járműről/műszerfalról több fotó is készülhet azonos fényviszonyokkal és OEM stílussal, egyszerű véletlen felosztás esetén a modell a műszerfal-hátteret memorizálná (**csoportos adatszivárgás**). Ezért a `src/data_split.py` modul **csoport-tudatos, OEM stílus szerint kiegyensúlyozott felosztást** végez a 35 független `vehicle_session_id` csoport szintjén:

| Halmaz | Képek száma | Arány | Jármű-munkamenetek | Felhasználás |
|---|---:|---:|---:|---|
| **Training set** | 2 596 | 54,2% | 19 session | Modell súlyok tanítása |
| **Validation set** | 1 089 | 22,7% | 8 session (mind a 8 OEM stílus 1–1×) | Hiperparaméter- és modellválasztás, Early Stopping |
| **Test set** | 1 104 | 23,1% | 8 session (mind a 8 OEM stílus 1–1×) | Kizárólag a végső független értékelésre |

*Megjegyzés:* A 8 eltérő OEM stílus miatt legalább 1–1 teljes független jármű-munkamenetet tettünk a validációs és a teszt halmazba minden stílusból, ami szigorúbb, valósághűbb általánosítási próbát jelent (~54% / 23% / 23%), miközben a modellválasztás során a teszthalmaz teljesen érintetlen maradt.

### Automatikus adatszivárgás-ellenőrzés (`reports/metrics/split_report.json`)
- Közös fájlútvonalak: **0**
- Közös MD5 hash-ek: **0**
- Közös `vehicle_session_id` csoportok: **0** → **Állapot: `PASSED`**

![Train / Validation / Test felosztás](../reports/figures/05_split_distribution.png)

---

## 5. Modellválasztás

A projektben **5 érdemben eltérő modellt** valósítottunk meg és hasonlítottunk össze (`src/baseline_model.py`, `src/models.py`):

1. **Klasszikus ML Baseline (`HOG + HSV + Logistic Regression`):**
   - 576 dimenziós Sobel-gradiens alapú HOG (8×8 cella × 9 irány) + 34 dimenziós HSV színhisztogram = 610 kézzel tervezett jellemző + `StandardScaler` + `LogisticRegression` (validáción hangolt `C=0.05`).
   - *Indoklás:* Objektív nem-mélytanulási alsó referencia.
2. **Saját tervezésű CNN (`DashboardCNN`, 341 550 paraméter):**
   - 4 blokkos konvolúciós hálózat (`3→32→64→128→192`), `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Dropout(0.35)`, 128 neuronos rejtett réteg, Kaiming (He) inicializálás.
   - *Indoklás:* Megmutatja egy nulláról tanított, kompakt konvolúciós hálózat viselkedését és kapacitáskorlátait többdomaines adatokon.
3. **ResNet18 – Feature Extraction (`resnet18_frozen`, 7 182 tanítható / 11,18M összes paraméter):**
   - ImageNet-en előre tanított reziduális gerinchálózat teljesen befagyasztva, csak a `Dropout(0.30) + Linear(512, 14)` fej tanul.
4. **ResNet18 – Fine-Tuning (`resnet18_finetuned`, 11,03M tanítható / 11,18M összes paraméter):**
   - A korai általános él-szűrők (`conv1`, `layer1`) befagyasztva maradnak; a `layer2`, `layer3`, `layer4` reziduális blokkok és a klasszifikációs fej finomhangolódik (`lr=4e-4`).
5. **MobileNetV3-Small – Fine-Tuning (`mobilenet_v3_small`, 1,53M paraméter, 5,96 MB):**
   - Depthwise-separable konvolúciókra és Squeeze-and-Excitation blokkokra épülő, mobil/beágyazott autós (edge) futtatásra optimalizált architektúra (`features[3:]` és a fej finomhangolása).

---

## 6. Modell tanítása és hiperparaméter-kísérletek

### Tanítási környezet és hiperparaméterek (`src/train.py`)
- **Hardver:** AMD Radeon RX 7800 XT (16 GB VRAM), `torch-directml` (DirectX 12) gyorsítással (`foreach=False` a natív GPU optimalizáló futtatáshoz).
- **Loss függvény:** `CrossEntropyLoss(label_smoothing=0.05)` – jobb valószínűség-kalibráció, csökkenti a túlmagabiztos hibákat.
- **Batch size:** `128` | **LR ütemezés:** `CosineAnnealingLR` (`eta_min = 0.02 * lr`) | **Early Stopping:** validációs Macro-F1 és Loss alapján (`patience = 4–5`).
- **Aktivációs függvények:** `ReLU` (`DashboardCNN`, `ResNet18`), `Hardswish` / `ReLU` (`MobileNetV3-Small`).
- **Inicializálás:** Kaiming (He) normál inicializálás a saját CNN-hez; ImageNet `DEFAULT` súlyok a transfer learning modellekhez.

### Fő modellek tanítási összefoglalója (validációs halmaz)

| Modell | Opt. / LR | Epoch (Best) | Train Acc | Val Acc | Val Macro-F1 | Val Loss | Train–Val rés | Tanítási idő |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `custom_cnn` | AdamW / 2e-3 | 16 (16) | 26,93% | 42,33% | 40,92% | 1,8803 | -15,40% | 141,3 s |
| `resnet18_frozen` | AdamW / 2.5e-3 | 12 (12) | 70,45% | 87,60% | 87,44% | 0,7773 | -17,15% | 106,9 s |
| `resnet18_finetuned` | AdamW / 4e-4 | 14* (9) | 99,58% | **100,00%** | **100,00%** | 0,3208 | -0,42% | 144,1 s |
| `mobilenet_v3_small` | AdamW / 1.2e-3 | 16 (16) | 99,61% | **99,91%** | **99,91%** | **0,3161** | -0,30% | 170,9 s |

*\*Early Stopping a 14. epochban megállította a `resnet18_finetuned` tanítását a 9. epochban elért optimális validációs eredmény után.*

![Fő mélytanulási modellek tanulási görbéi](../reports/figures/06_learning_curves_main_models.png)

### Hiperparaméter- és regularizációs ablációs vizsgálat (`DashboardCNN`)

| Kísérlet | Optimalizáló | LR | Augmentation | Dropout | Train Acc | Best Val Acc | Val Macro-F1 | Train–Val rés |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `custom_cnn` (referencia) | AdamW | 2e-3 | Igen (erős) | 0,35 | 26,93% | 42,33% | 40,92% | -15,40% (alultanulás) |
| `ablation_cnn_sgd` | SGD (mom=0.9, Nesterov) | 2.5e-2 | Igen (erős) | 0,35 | 18,95% | 29,20% | 26,30% | -10,25% (lassabb konv.) |
| `ablation_cnn_no_reg` | AdamW | 2e-3 | **Nem** | **0,00** | **89,60%** | **83,84%** | **83,64%** | **+5,76% (overfitting)** |

![Ablációs tanulási görbék](../reports/figures/07_learning_curves_ablation.png)

**Kulcskövetkeztetések az ablációból:**
1. **AdamW vs. SGD:** Az adaptív lépésközű `AdamW` jelentősen gyorsabban tanul az erős augmentációs zaj mellett (`42,33%` vs. `29,20%` Val Acc).
2. **Alultanulás vs. Túltanulás (Bias–Variance kompromisszum):** Az `ablation_cnn_no_reg` (augmentáció és dropout nélkül) 12 epoch alatt `89,60%` Train / `83,84%` Val pontosságot ért el (megjelenik a `+5,76%p` overfitting rés). Amint azonban a kis 341K paraméteres CNN-re rátettük az agresszív multi-domain augmentációt (`RandomInvert + RandomPerspective + RandomGrayscale + Dropout 0.35`), a modell kapacitása és 16 epochja kevésnek bizonyult (**underfitting / túl erős regularizáció**). Ezzel szemben az előre tanított modellek ugyanezen erős augmentáció mellett ~100%-ot értek el!

---

## 7. Transfer Learning

A kísérletek tankönyvi tisztasággal igazolják a transfer learning három szintje közötti különbséget:
1. **Feature Extraction (`resnet18_frozen`):** Mindössze **7 182** tanítható paraméterrel `87,95%` tesztpontosságot ér el (+46%p a nulláról tanított `custom_cnn`-hez képest), de a befagyasztott ImageNet-szűrők természetes textúrákra optimalizálódtak, így ~12% hibahatáron platóznak.
2. **Részleges Fine-Tuning (`resnet18_finetuned`):** A `layer2`, `layer3`, `layer4` feloldásával a hálózat a korai általános éldetektorokra építve villámgyorsan adaptálja magasabb rétegeit a 14 ISO 2575 piktogramhoz, és már a 9. epochra eléri az **100,00%** validációs és tesztpontosságot.
3. **Architektúra-összehasonlítás (`ResNet18` vs. `MobileNetV3-Small`):** A **7× kisebb tárhelyű** (`5,96 MB` vs. `42,74 MB`) és **7,3× kevesebb paraméterű** (`1,53M` vs. `11,18M`) `MobileNetV3-Small` gyakorlatilag azonos pontosságot (**99,91%**) nyújt, így okostelefonos vagy beágyazott autós hardverre ideális választás, míg szerver/GPU oldalon a `ResNet18` még gyorsabb (`0,46 ms` vs. `2,86 ms` DirectML-en).

---

## 8. Modellek értékelése (független teszthalmaz, n = 1 104)

A validációs halmaz alapján kiválasztott fő modell a **`resnet18_finetuned`**. Az összes modell egyszeri, független teszthalmaz-kiértékelése (`reports/metrics/test_comparison_table.csv`):

| Modell | Test Acc | Macro Prec. | Macro Recall | Macro F1 | ROC-AUC (OvR) | ms / kép | Méret (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`HOG+HSV+LogReg`) | 51,27% | 51,37% | 51,28% | 51,19% | 0,8996 | 1,28 | 0,05 |
| Saját CNN (`DashboardCNN`) | 41,58% | 42,32% | 41,57% | 39,86% | 0,8793 | 0,33 | 1,31 |
| ResNet18 (`frozen`) | 87,95% | 88,38% | 87,99% | 87,81% | 0,9928 | 0,47 | 42,74 |
| MobileNetV3-Small (`finetuned`) | 99,91% | 99,91% | 99,91% | 99,91% | 1,0000 | 2,86 | 5,96 |
| **ResNet18 (`finetuned`) ★** | **100,00%** | **100,00%** | **100,00%** | **100,00%** | **1,0000** | **0,46** | 42,74 |

![Modellek összehasonlítása](../reports/figures/08_model_comparison_test.png)
![Konfúziós mátrix – ResNet18 Fine-Tuned](../reports/figures/09_confusion_matrix_best_model.png)
![Konfúziós mátrix – Baseline](../reports/figures/09b_confusion_matrix_baseline.png)
![Multi-class ROC görbék](../reports/figures/10_roc_curves_best_model.png)

### Bias–Variance elemzés
- **Baseline:** `Train 99,54%` vs. `Test 51,27%` → **extrém magas variancia (overfitting)**; a rögzített HOG cellarács képtelen lekezelni az eltolást, elforgatást, tükrözést és 8 különböző hátteret.
- **Saját CNN (erős augmentációval):** `Train 26,93%` vs. `Test 41,58%` → **magas bias (underfitting)** a kis modellkapacitás + erős augmentáció kombinációja miatt.
- **ResNet18 Frozen:** `Train 70,45%` vs. `Test 87,95%` → közepes bias a befagyasztott jellemzőkinyerő miatt, alacsony variancia.
- **ResNet18 Fine-Tuned & MobileNetV3-Small:** `Train ~99,6%` vs. `Test 99,91%–100,00%` → **optimális bias–variance egyensúly**, nincs túltanulás.

---

## 9. Hibaelemzés

Mivel a `resnet18_finetuned` 0 hibát vétett az 1 104 független tesztképen (átlagos predikciós konfidencia: **95,86%**), a hibaelemzést **három szinten** végeztük el:

1. **A gyengébb és a 2. legjobb modell konkrét hibái (osztályonkénti bontás alapján):**
   - **Baseline (`HOG+HSV+LogReg`):** Legrosszabb osztályok: `fog_light` (F1 = 30,2%), `check_engine` (F1 = 36,6%), `seatbelt` (F1 = 40,5%) és `airbag_srs` (F1 = 41,5%) – a két ülő alakos ikon (`seatbelt` ↔ `airbag_srs`) és a két fényszóró (`high_beam` ↔ `fog_light`) erősen keveredik.
   - **ResNet18 Frozen (`87,95%`):** Leggyengébb visszahívású (Recall) osztályok: `check_engine` (Recall = 67,9%, F1 = 80,3%), `oil_pressure` (Recall = 72,2%, F1 = 79,2%) és `coolant_temp` (F1 = 80,5%) – az összetett sziluettek és vékony hullámvonalak finomhangolás nélkül nehezebben elkülöníthetők.
   - **MobileNetV3-Small (`99,91%`):** Mindössze **1etlen tévesztés** az 1 104 tesztképből: egy `esp_traction` mintát `low_fuel`-nek sorolt be (`esp_traction` Recall = 98,75%, `low_fuel` Precision = 98,75%).
2. **Alcsoport-szintű robusztusság (`11_error_analysis_subgroups.png`):**
   - A `resnet18_finetuned` 100%-os pontosságot tartott fenn minden alcsoportban: erős elmosódás (`high_blur`, n=308), erős fény/tükröződés (`bright_glare`, n=522), sötét fotók (`dark`, n=274), részleges kitakarás (`occluded=True`, n=129), mind a 8 vizuális domain és mind a 8 OEM stílus.
3. **Bizonytalanság-elemzés (legnehezebb tesztképek, `12_error_gallery.png` és `14_gradcam_hard_examples.png`):**
   - A legalacsonyabb konfidenciájú minták (`67%–76%`) jellemzően **extrém alacsony kontrasztú** (pl. sárga vékony körvonal szemcsés szürke `light_lcd` háttéren, bal oldali kitakarással, tükrözött `CHECK` felirattal – `0,67`) vagy **erős mozgáselmosódás + plexi csillanás** kombinációjú (`door_open`, `blur=1,97`, `glare=0,65` – `0,75`) esetek.
4. **Valós saját képek vizsgálata (Sim-to-Real tapasztalat):**
   - Az 1. iterációban saját telefonos/webes képeken alacsony volt a sikeresség; a 2. iteráció 8-domaines tanítása + az **Auto-ROI** ikon-kivágás + a **6× TTA** és a GUI **Zoom** csúszkája látványosan csökkentette ezt a rést, emellett a GUI-ból közvetlenül menthetők saját fotók a `data/external/` mappába (`check_engine` mappában már tesztelve).

![Alcsoportos hibaelemzés](../reports/figures/11_error_analysis_subgroups.png)
![Legbizonytalanabb tesztképek galériája](../reports/figures/12_error_gallery.png)

---

## 10. Interpretálhatóság és felelősségteljes MI

### 10.1. Grad-CAM és t-SNE elemzés (`src/interpretability.py`)
- **Grad-CAM (saját PyTorch forward/backward hook implementáció a `layer4[-1].conv2` rétegen):**
  - A helyes predikcióknál (`13_gradcam_correct_examples.png`) a hőtérkép pontosan a piktogram **szemantikus magjára** koncentrál: a felkiáltójelre (`brake_system`, `tpms_tire`), az `ABS` feliratra, a `+`/`-` akkumulátor-testre, az olajoskanna testére és cseppjére, a hőmérő gömbjére és a hullámokra, függetlenül attól, hogy a háttér fehér, fémes vagy sötét.
  - A legnehezebb, zajos/tükröződő eseteknél (`14_gradcam_hard_examples.png`) is kizárja a bal oldali fekete kitakarást és a plexi tükröződését, és magára az ikonra fókuszál.
- **t-SNE 2D embedding vizualizáció (`15_embedding_tsne.png`):**
  - A 512 dimenziós `avgpool` jellemzővektorok PCA(32) → t-SNE(2) vetülete **14 élesen elkülönülő, kompakt klasztert** mutat átfedés nélkül, igazolva, hogy a modell osztály-invariáns, robusztus reprezentációt tanult meg mind a 8 vizuális domain felett.

![Grad-CAM helyes példák](../reports/figures/13_gradcam_correct_examples.png)
![Grad-CAM nehéz példák](../reports/figures/14_gradcam_hard_examples.png)
![t-SNE jellemzőtér](../reports/figures/15_embedding_tsne.png)

### 10.2. Korlátok, torzítások, megbízhatóság és etikai szempontok
- **Biztonságkritikus alkalmazási kockázat:** Egy piros figyelmeztetés (*Alacsony olajnyomás*, *Fékhiba*) téves besorolása kék/sárga jelzésként közvetlen anyagi kárt vagy balesetveszélyt okozhat. Ezt mérsékli a `70%` alatti kötelező figyelmeztetés és a felhasználói felelősségi tájékoztatás (a modell segédeszköz, nem helyettesíti a jármű kézikönyvét vagy a szakszervizt).
- **Sim-to-Real és lefedettségi korlátok:** A rendszer 14 leggyakoribb ISO 2575 piktogramra tanított; gyártó-specifikus egyedi ikonokat, villogó vs. folyamatos jelzést (idősoros/videó információ) vagy egy teljes műszerfalon egyszerre 4–5 világító jelzést (objektumdetektálás) jelenleg külön nem kezel.
- **Adatvédelem:** Valós autós fotók gyűjtésekor ügyelni kell az EXIF GPS-adatok eltávolítására, valamint arra, hogy a műszerfal melletti kijelzőkön (navigáció, kihangosító) látható személyes adatok ne kerüljenek a tanítóhalmazba.

---

## 11. GitHub és reprodukálhatóság

- **Teljes reprodukálhatóság:** Minden véletlenszám-generátor (`random`, `numpy`, `torch`) rögzített `RANDOM_SEED = 42` maggal inicializálódik (`src/utils.py`), a csomagverziók a `requirements.txt`-ben találhatók, és a teljes folyamat egyetlen paranccsal (`python run_all.py`) vagy a `gui.py` alkalmazásból újrafuttatható.
- **Tiszta GitHub repository és fejlesztési commit-történet:** A projekt helyi Git repository-ja a fejlesztési fázisoknak megfelelő, logikusan tagolt commitokkal készült el (`.gitignore`-ral kizárva a nagy `.venv/`, nyers/feldolgozott képmappák és `.pt` súlyfájlok, miközben az összes forráskód, riport, metrika, dokumentáció és ábra verziókezelve van).

---

## 12. MI-eszközök használatának dokumentálása

A projekt elkészítése során generatív MI kódolási asszisztens (**Antigravity**) került felhasználásra az alábbi munkafolyamatokban:
- A moduláris Python projektstruktúra (`src/`), az ISO 2575 parametrikus ikon-renderelő és a multi-domain adatgenerátor implementálása.
- A PyTorch + `torch-directml` (AMD Radeon RX 7800 XT) tanítási, értékelési, Grad-CAM és TTA inferencia-modulok kidolgozása és hibakeresése (pl. OpenCV 5 HOG kompatibilitás, DirectML `foreach=False`, Windows UTF-8 alfolyamat-kezelés).
- A 6 füles PyCharm asztali GUI (`gui.py`), a Jupyter notebook (`notebooks/teljes_projekt.ipynb`) és a dokumentáció (`.md` / `.docx`) szerkesztése.

A projekt teljes forráskódját, architektúraválasztását, adatszivárgás-mentes felosztási logikáját, hiperparaméter- és ablációs döntéseit, valamint a mért eredmények szakmai értékelését a hallgató átnézte, lefuttatta saját hardveren és felkészült azok önálló bemutatására az előadás során.
