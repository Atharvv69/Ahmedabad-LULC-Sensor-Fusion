# Multi-Seasonal Optical and C-Band SAR Fusion for Land Cover Classification in Ahmedabad

[![CRS](https://img.shields.io/badge/CRS-EPSG%3A32643%20(UTM%2043N)-blue)](#study-area-and-dataset)
[![Resolution](https://img.shields.io/badge/Spatial%20Resolution-10%20m-green)](#study-area-and-dataset)
[![Validation](https://img.shields.io/badge/Evaluation-300%20Human--Verified%20Points%20(Olofsson)-orange)](#ablation-results-300-human-verified-test-points)

---

## 1. Problem & Motivation

Mapping land cover in semi-arid Indian cities like Ahmedabad with a single Sentinel-2 composite runs into two stubborn spectral confusions:

1. **Urban concrete vs. bare open ground.** After harvest or during dry months, bare agricultural soil, river sandbars, cleared construction earthworks, and low-albedo concrete/asphalt look very similar across visible, NIR, and SWIR bands.
2. **Seasonal crops vs. trees and scrub.** During peak post-monsoon growth (October–November), irrigated crops and perennial urban or riparian trees both have high chlorophyll and NIR reflectance.

This project tests how much seasonal phenology and C-band SAR backscatter/texture help—and where weak-supervision domain shift breaks down—across the Ahmedabad Urban Agglomeration and surrounding Sabarmati basin. Using fixed `RandomForestClassifier` hyperparameters, I compare five feature combinations (`Tier 1`, `Tier 2`, `SAR-Only`, `Optical + SAR`, and `Tier 3`), training on `241` weakly-supervised endmember polygons (`5,833` pixels) and evaluating independently on `300` blind, human-verified points stratified by the Tier 3 map following Olofsson et al. (2014).

---

## 2. Study Area and Dataset

- **Bounding Box (WGS 84):** `[72.42, 22.90, 72.72, 23.18]` (`lon_min, lat_min, lon_max, lat_max`)
- **Common Grid:** `EPSG:32643` (WGS 84 / UTM Zone 43N), `10.0 m × 10.0 m` pixels, `3153 × 3128` grid (`9,862,584` pixels/band, `986.26 km²`), affine transform `(10.0, 0.0, 235340.0, 0.0, -10.0, 2565790.0)`. All GeoTIFFs are stored in `float32` and verified to have `0` NaN/Inf pixels.

| Dataset (`data/raw/`) | GEE Collection | Date Window | Preprocessing | Bands |
|---|---|---|---|---:|
| `s2_post_monsoon_2024.tif` | `COPERNICUS/S2_SR_HARMONIZED` | `2024-10-01` to `2024-11-30` (20 scenes) | `CLOUDY_PIXEL_PERCENTAGE < 40`, Cloud Score+ `cs_cdf >= 0.65`, scaled to `[0, 1]`, `.median()` | 10 |
| `s2_pre_monsoon_2025.tif` | `COPERNICUS/S2_SR_HARMONIZED` | `2025-04-01` to `2025-05-31` (26 scenes) | Same Cloud Score+ pipeline for dry-season baseline | 10 |
| `s1_sar_2024_2025.tif` | `COPERNICUS/S1_GRD` | `2024-10-01` to `2025-05-31` (39 scenes) | `IW`, `VV+VH`, `DESCENDING` pass only; `.median()` in linear power ($10^{\mathrm{dB}/10}$) then converted back to dB | 2 |
| `esa_worldcover_2021.tif` | `ESA/WorldCover/v200` | `2021` baseline (1 mosaic) | Nearest-neighbor reprojection (used as training prior and baseline disagreement reference) | 1 |

![Study Area Overview](outputs/figures/01_study_area_sensor_overview.png)

---

## 3. Feature Engineering & Olofsson Sampling Design

All 34 co-registered bands are built in [`src/features.py`](src/features.py) and saved to `data/processed/ahmedabad_features_34band.tif`:

- **Tier 1 — Post-Monsoon Optical (15 features, bands `0..14`):** 10 Sentinel-2 reflectance bands (`post_B2`–`post_B12`) + 5 indices (`post_NDVI`, `post_NDVI_re`, `post_MNDWI`, `post_NDBI`, `post_BSI`).
- **Tier 2 — Multi-Seasonal Optical (26 features, bands `0..25`):** Tier 1 + 5 pre-monsoon indices (`pre_NDVI`, `pre_NDVI_re`, `pre_MNDWI`, `pre_NDBI`, `pre_BSI`) + 6 seasonal deltas (`d_NDVI`, `d_NDVI_re`, `d_NDBI`, `d_BSI`, `d_B4`, `d_B11` = Post minus Pre).
- **SAR-Only (8 features, bands `26..33`):** `sar_VV_dB`, `sar_VH_dB`, `sar_VH_VV_ratio_dB = VH_dB - VV_dB`, linear-power `sar_NDPI`, and 4 symmetric `7 × 7` GLCM textures (`contrast`, `homogeneity`, `entropy`, `dissimilarity`) averaged over `0°, 45°, 90°, 135°`. Raw `sar_VV_dB` is clipped to `[-20.0, 2.0] dB` before 32-level quantization so `+31.45 dB` corner-reflector spikes do not compress texture contrast (verified against `skimage.feature.graycomatrix` via `verify_glcm_against_skimage()`).
- **Optical + SAR (23 features):** Tier 1 (`0..14`) + SAR-Only (`26..33`).
- **Tier 3 — Full Multi-Seasonal + SAR (34 features, bands `0..33`):** All 34 bands combined.

### 5-Class Taxonomy & Human vs. ESA WorldCover 2021 Audit
1. `Water Bodies` (`N = 54` human-verified)
2. `Built-up / Impervious` (`N = 74`)
3. `Cropland / Agriculture` (`N = 47`)
4. `Tree Cover / Natural Scrub & Grass` (`N = 65`)
5. `Barren / Open Ground` (`N = 60`: bare soil, river sandbars, cleared construction earthworks, harvested fallow plots)

To avoid circular evaluation on rule-filtered training polygons (`data/labels/ahmedabad_lulc_polygons.geojson`, `241` polygons / `5,833` pixels), we drew `300` stratified random points (`60` per mapped Tier 3 class, `>= 250 m` spacing, `>= 150 m` outside every training polygon) and visually labeled all `300` points from `160 m × 160 m` sub-meter `Esri.WorldImagery` cutouts (`data/labels/independent_test_points.csv`). Comparing these 2024–2025 human labels against ESA WorldCover 2021 revealed **`142 / 300` (`47.33%`) disagreement**, driven by rapid peri-urban earthworks/construction and seasonal shifts along the Sabarmati river/basin.

![Spatial Blocks and Separability](outputs/figures/02_spatial_blocks_and_separability.png)

---

## 4. Ablation Results (300 Human-Verified Test Points)

Every model uses `RandomForestClassifier(n_estimators=300, max_depth=18, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=42)` trained on the `241` weakly-supervised polygons and evaluated exclusively on the `300` human-verified points via [`src/validation.py`](src/validation.py).

### Overall Independent Test Performance (`outputs/tables/01_ablation_overall_metrics.csv`)

| Model | Features | Test OA (`N=300`) | Cohen's Kappa | Macro-F1 | Macro-IoU |
|---|---:|---:|---:|---:|---:|
| **Tier 1 (Post-Monsoon Optical)** | 15 | **`66.33%`** | **`0.5815`** | **`0.6544`** | **`0.5100`** |
| **Optical + SAR (Post-Monsoon + SAR)** | 23 | `63.33%` | `0.5423` | `0.6348` | `0.4861` |
| **Tier 2 (Multi-Seasonal Optical)** | 26 | `61.67%` | `0.5206` | `0.6026` | `0.4654` |
| **Tier 3 (Full Multi-Seasonal + SAR)** | 34 | `59.33%` | `0.4917` | `0.5864` | `0.4467` |
| **SAR-Only (C-Band Backscatter + GLCM)** | 8 | `49.00%` | `0.3640` | `0.4974` | `0.3442` |

### Class-Wise F1 & Producer's / User's Accuracy Highlights (`outputs/tables/02_ablation_classwise_metrics.csv`)

| Class (`N`) | Tier 1 F1 (`PA / UA`) | Optical + SAR F1 (`PA / UA`) | Tier 3 F1 (`PA / UA`) |
|---|---:|---:|---:|
| `1`: Water Bodies (`54`) | `0.8468` (`87.0% / 82.5%`) | `0.8545` (`87.0% / 83.9%`) | **`0.8772`** (`92.6% / 83.3%`) |
| `2`: Built-up / Impervious (`74`) | **`0.8493`** (`83.8% / 86.1%`) | `0.7313` (`66.2% / 81.7%`) | `0.7463` (`67.6% / 83.3%`) |
| `3`: Cropland / Agriculture (`47`) | **`0.5175`** (`78.7% / 38.5%`) | `0.4737` (`57.4% / 40.3%`) | `0.2991` (`34.0% / 26.7%`) |
| `4`: Tree Cover / Natural Scrub & Grass (`65`) | `0.6139` (`47.7% / 86.1%`) | **`0.6949`** (`63.1% / 77.4%`) | `0.5760` (`55.4% / 60.0%`) |
| `5`: Barren / Open Ground (`60`) | **`0.4444`** (`36.7% / 56.4%`) | `0.4194` (`43.3% / 40.6%`) | `0.4333` (`43.3% / 43.3%`) |

### Paired McNemar & 1,000-Iteration Stratified Bootstrap Tests (`outputs/tables/03_mcnemar_significance_tests.csv`)

| Comparison | Subset | OA Gain (95% Bootstrap CI) | Net Errors Fixed (`n01 - n10`) | Exact $p$-value |
|---|---|---:|---:|---:|
| `Tier 1 -> Tier 2` | Overall (`N=300`) | `-4.67%` (`[-9.01%, -0.33%]`) | `-14` | `0.0704` |
| `Tier 2 -> Tier 3` | Overall (`N=300`) | `-2.33%` (`[-6.33%, +1.67%]`) | `-7` | `0.3240` |
| `Tier 1 -> Optical + SAR` | Overall (`N=300`) | `-3.00%` (`[-8.00%, +1.67%]`) | `-9` | `0.2976` |
| `Tier 1 -> Tier 3` | Overall (`N=300`) | `-7.00%` (`[-12.33%, -1.33%]`) | `-21` | `0.0220` |
| `SAR-Only -> Tier 3` | Overall (`N=300`) | **`+10.33%`** (`[+4.67%, +16.67%]`) | **`+31`** | `0.0035` |
| `SAR-Only -> Tier 3` | Changed Since WC 2021 (`N=142`) | **`+19.72%`** (`[+11.97%, +28.87%]`) | **`+28`** | **`9.02e-05`** |

![Confusion Matrices](outputs/figures/03_ablation_confusion_matrices.png)

![Permutation Feature Importance](outputs/figures/03_permutation_importance.png)

---

## 5. Olofsson (2014) Area-Adjusted Estimates & Scientific Analysis (`986.26 km²`)

Applying [`compute_olofsson_area_adjusted_metrics`](src/validation.py) to the Tier 3 error matrix and full-scene map proportions yields an **Olofsson Area-Adjusted Overall Accuracy of `55.49% ± 5.74%` (`95% CI`)** (`outputs/tables/05_olofsson_area_adjusted_statistics.csv`):

| Land Cover Class | Mapped Area (`km²`) | Unbiased Area ± 95% CI (`km²`) | Adjusted User's Acc | Adjusted Producer's Acc |
|---|---:|---:|---:|---:|
| Water Bodies | `4.70` | `16.79 ± 12.98` | `83.33% ± 9.51%` | `23.33% ± 18.14%` |
| Built-up / Impervious | `285.06` | `311.85 ± 38.62` | `83.33% ± 9.51%` | `76.17% ± 7.03%` |
| Cropland / Agriculture | `254.97` | `181.95 ± 47.82` | `26.67% ± 11.28%` | `37.37% ± 12.63%` |
| Tree Cover / Natural Scrub & Grass | `279.06` | `277.12 ± 48.45` | `60.00% ± 12.50%` | `60.42% ± 8.86%` |
| Barren / Open Ground | `162.47` | `198.55 ± 46.15` | `43.33% ± 12.64%` | `35.46% ± 9.95%` |

### Why Did Tier 1 (`66.33%`) Outperform Tier 3 (`59.33%`) Overall?
Evaluating on blind, non-circular human labels exposed a real **weak-supervision domain shift** hidden by our earlier internal polygon CV:
1. **Stale 2021 WorldCover Training Priors + Strict Endmember Rules:** The `241` training polygons were conditioned on 2021 WorldCover masks (`wc == 50`, `wc == 40`, `wc in [10, 20]`) plus narrow physical thresholds (`VV_dB > -8.5` for Built-up, `d_NDVI > 0.18` for Cropland). With `47.33%` of the landscape having shifted or disagreed since 2021, adding multi-seasonal and SAR channels caused `Tier 2` and `Tier 3` to overfit those narrow endmember boundaries—misclassifying smooth/low-rise `Built-up` roofs as `Barren / Open Ground` (`19 / 74` points) and misclassifying year-round irrigated `Cropland` vs. harvested fallow fields (`15` predicted `Tree/Grass`, `11` predicted `Barren`).
2. **Static Imagery Ambiguity on Harvested Fallow Plots:** In static single-year `Esri.WorldImagery` cutouts, freshly harvested fallow cropland and cleared open ground look visually identical unless multi-year parcel history is available.
3. **Where Multi-Sensor Fusion & SAR Clearly Excelled:**
   - **Water Bodies:** `Tier 3` achieved the highest Water accuracy across all 5 models (`F1 = 0.8772`, `PA = 92.59%`, `50 / 54`).
   - **Land-Cover Change Zones (`N = 142` Changed Since WC 2021):** `Tier 3` outperformed `Tier 1` (`58.45%` vs. `57.04%`), `Tier 2` (`55.63%`), and `SAR-Only` (`38.73%`, McNemar $p = 9.02 \times 10^{-5}$).
   - **SAR Physical Signal:** `sar_VV_dB` ranked `#2` overall in independent test permutation importance (`0.07073 ± 0.01194` Macro-F1 drop), behind only `post_MNDWI` (`0.11760`).
   - **Landmark Physical Corrections:** At SVPI Airport apron and Sabarmati dry sandbars (`outputs/figures/03_landmark_disagreement_audit.png`), `Tier 3` correctly uses low `sar_VV_dB` backscatter to separate flat open tarmac and river sandbars from surrounding corner-reflecting `Built-up` blocks that `Tier 1` confuses.

![Landmark Disagreement Audit](outputs/figures/03_landmark_disagreement_audit.png)

![Full Scene LULC Maps and Uncertainty](outputs/figures/03_lulc_maps_and_uncertainty.png)

---

## 6. Repository Layout & Reproduction (Google Colab)

```text
Ahmedabad-LULC-Sensor-Fusion/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── features.py          # 34-band spectral, phenology, RLE GLCM & skimage unit test
│   └── validation.py        # 5-model eval, Olofsson (2014) area estimator, McNemar+bootstrap, inference
├── data/
│   ├── README.md            # GEE collections, EPSG:32643 grid & download instructions
│   ├── labels/
│   │   ├── spatial_blocks.geojson
│   │   ├── ahmedabad_lulc_polygons.geojson    # Weakly-supervised training polygons only
│   │   └── independent_test_points.csv        # 300 Tier-3-stratified human-verified points
│   ├── raw/                 # (git-ignored GeoTIFFs from GEE)
│   └── processed/           # (git-ignored 34-band stack, LULC & entropy GeoTIFFs)
├── notebooks/
│   ├── 01_data_acquisition_and_preprocessing.ipynb
│   ├── 02_feature_engineering_and_labeling.ipynb
│   └── 03_ablation_modeling_and_validation.ipynb
└── outputs/
    ├── figures/             # Optimized PNG figures (<5 MB each)
    └── tables/              # CSV metric, McNemar, importance & Olofsson tables
```

### How to Run (Google Colab)
Each notebook includes a top setup cell that detects Google Colab, clones/pulls this repository, mounts Google Drive (`MyDrive/Ahmedabad_LULC_Pipeline/data/{raw,processed}`), symlinks `data/raw` and `data/processed`, installs geospatial dependencies, and recomputes/overwrites all outputs cleanly on every run:

1. Run `notebooks/01_data_acquisition_and_preprocessing.ipynb` (enter your `EE_PROJECT` when prompted to export `data/raw/*.tif`).
2. Run `notebooks/02_feature_engineering_and_labeling.ipynb` (runs `verify_glcm_against_skimage()`, builds the 34-band stack, generates `ahmedabad_lulc_tier3.tif`, draws `300` Olofsson-stratified test points, and exports contact sheets `02_test_cutouts_sheet_01.png`–`06.png`).
3. Populate `human_verified_class` (`1..5`) for all `300` rows in `data/labels/independent_test_points.csv`.
4. Run `notebooks/03_ablation_modeling_and_validation.ipynb` (validates `0` missing `human_verified_class` entries, evaluates all 5 models, computes Olofsson area estimates, and exports all final tables and figures).

---

## 7. Next Steps & Recommendations

- **Replace weak-supervision training masks with human-verified training polygons:** Training on manually verified 2024–2025 polygons (including low-rise smooth roofs in `Built-up` and double-cropped/fallow parcels in `Cropland`) rather than 2021 WorldCover-filtered endmembers is the single highest-leverage fix to unlock Tier 3's full multi-sensor potential.
- **Add dual-orbit or temporal SAR variance:** Incorporating `ASCENDING` alongside `DESCENDING` Sentinel-1 tracks or multi-date VV/VH standard deviation would help separate low-backscatter flat roofs from bare soil.
