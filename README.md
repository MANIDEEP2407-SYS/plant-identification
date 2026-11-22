# GeoTree — Multi-View Urban Tree Species Identification

Preliminary experiments for **IRIS'27** (Shaastra, IIT Madras), submission deadline **15 Oct 2026**.

## Research question
Does combining overhead (aerial) imagery with street-level imagery improve
urban tree species classification compared with using either source alone, and
how does the gain change across cities and when one view is missing?

## Scope (3-day execution)
- **Cities:** New York City, San Francisco, Washington DC (open municipal
  inventories, CC0).
- **Species:** 8–10 shared, common, visually distinct species.
- **Overhead:** NAIP RGB tiles (US public domain) via Microsoft Planetary
  Computer STAC API.
- **Street-level:** Mapillary API v4 (CC BY-SA 4.0, free token).
- **Models:**
  1. aerial-only (frozen ResNet-50 + logistic regression)
  2. street-only (same)
  3. multi-view concat fusion (both features concatenated + classifier)
- **Splits:** geographic blocks (5-char geohash), no tree in train and test.
- **Metrics:** Top-1 accuracy, macro-F1, per-class precision/recall,
  confusion matrix, bootstrap 95% CIs, one-view-missing degradation.

## Honest caveats
Three days is not enough time to fine-tune a backbone, so we extract frozen
ImageNet features and train a linear/MLP head. Numbers are **preliminary**.
The abstract will label them as such.

## Repository layout
```
plant identification/
├── README.md
├── requirements.txt
├── config.yaml
├── .env.example
├── src/
│   ├── data/
│   │   ├── inventories.py    # Fetch & normalize city inventories
│   │   ├── species.py        # Pick shared species set
│   │   ├── overhead.py       # NAIP tiles via Planetary Computer
│   │   ├── streetlevel.py    # Mapillary fetch & pair
│   │   └── splits.py         # Geohash block splits
│   ├── models/
│   │   ├── features.py       # Frozen ResNet-50 feature extractor
│   │   └── heads.py          # Logistic / MLP heads, fusion
│   ├── train.py              # Train three heads
│   └── evaluate.py           # Metrics, CIs, confusion matrices
├── scripts/
│   ├── 01_build_dataset.py
│   ├── 02_extract_features.py
│   ├── 03_train_and_evaluate.py
│   └── run_all.ps1
└── data/, results/           # Created at runtime
```

## Running

See `scripts/run_all.ps1`. You will need:
- Python 3.10+
- A free Mapillary API token (https://www.mapillary.com/dashboard/developers)
  placed in `.env` as `MAPILLARY_TOKEN=...`

## Attribution
- NAIP imagery: USDA Farm Service Agency, public domain.
- Street-level imagery: © Mapillary contributors, CC BY-SA 4.0.
- Tree inventories: NYC Parks (CC0), San Francisco Urban Forest Map (CC0),
  District Department of Transportation (CC0).

## Not for production
Research prototype. Field verification is required before any ecological or
operational use.
