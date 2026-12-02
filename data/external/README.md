# Külső / saját műszerfal-fotók integrálása

Ebbe a mappába helyezhetsz saját okostelefonnal készített műszerfal-fotókat vagy
nyilvános adathalmazokból (pl. Kaggle *Car Dashboard Warning Lights*, Roboflow) származó
kivágott ikonokat.

## Elvárt mappastruktúra

```
data/external/
├── check_engine/
│   ├── foto_01.jpg
│   └── ...
├── oil_pressure/
├── battery_charge/
├── brake_system/
├── abs_warning/
├── airbag_srs/
├── coolant_temp/
├── tpms_tire/
├── esp_traction/
├── seatbelt/
├── high_beam/
├── fog_light/
├── low_fuel/
└── door_open/
```

A `python -m src.dataset_generator` futtatásakor a script automatikusan beolvassa a fenti
mappákban talált `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` fájlokat, `source="external"`
jelöléssel látja el őket, majd az adattisztító (`src.data_cleaning`) és csoport-tudatos
felosztó (`src.data_split`) modulok adatszivárgás-mentesen beillesztik őket a pipeline-ba.
