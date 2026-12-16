# Multi-Seasonal Optical and C-Band SAR Fusion for Land Cover Classification in Ahmedabad

[![CRS](https://img.shields.io/badge/CRS-EPSG%3A32643%20(UTM%2043N)-blue)](#2-study-area-and-dataset)
[![Resolution](https://img.shields.io/badge/Spatial%20Resolution-10%20m-green)](#2-study-area-and-dataset)
[![Validation](https://img.shields.io/badge/Evaluation-300%20Human--Verified%20Points%20(Olofsson)-orange)](#4-weak-supervision-ablation-results-n--300-human-verified-points)

---

## 1. Problem & Motivation

Mapping land cover in semi-arid Indian cities such as Ahmedabad from a single Sentinel-2 composite runs into two persistent spectral confusions:

1. **Urban impervious surfaces vs. barren/fallow open ground.** After harvest or in dry pre-monsoon months, bare soil, river sandbars, cleared construction earthworks, and asphalt/concrete share high brightness and overlapping visible–SWIR reflectance.
2. **Seasonal crops vs. perennial trees and scrub.** During peak post-monsoon growth (October–November), irrigated agriculture and urban/riparian tree canopy both exhibit high chlorophyll absorption and elevated NIR reflectance.

This repository investigates the contribution—and failure modes—of adding dry pre-monsoon optical phenology and C-band Sentinel-1 SAR backscatter/GLCM texture across five fixed-hyperparameter Random Forest configurations (`Tier 1`, `Tier 2`, `SAR-Only`, `Optical + SAR`, and `Tier 3`). The primary experiment trains on `241` weakly-supervised endmember polygons (`5,833` pixels) and evaluates independently on `300` human-verified points stratified by the mapped Tier 3 classes following Olofsson et al. (2014). A follow-up **Section 2B** 5-fold spatial-block cross-validation experiment trains and evaluates directly on the `300` human-verified points to isolate weak-supervision label noise from true multi-sensor separability.

---

## 2. Study Area and Dataset

- **Bounding Box (WGS 84):** `[72.42, 22.90, 72.72, 23.18]` (`lon_min, lat_min, lon_max, lat_max`)
- **Common Grid:** `EPSG:32643` (WGS 84 / UTM Zone 43N), `10.0 m × 10.0 m` pixels, `3153 × 3128` grid (`9,862,584` pixels/band, `986.26 km²`), affine transform `(10.0, 0.0, 235340.0, 0.0, -10.0, 2565790.0)`. All GeoTIFFs are stored in `float32` and verified to have `0` NaN/Inf pixels.

| Dataset (`data/raw/`) | GEE Collection | Date Window | Preprocessing | Bands |
|---|---|---|---|---:|
| `s2_post_monsoon_2024.tif` | `COPERNICUS/S2_SR_HARMONIZED` | `2024-10-01` to `2024-11-30` (20 scenes) | `CLOUDY_PIXEL_PERCENTAGE < 40`, Cloud Score+ `cs_cdf >= 0.65`, scaled to `[0, 1]`, `.median()` | 10 |
| `s2_pre_monsoon_2025.tif` | `COPERNICUS/S2_SR_HARMONIZED` | `2025-04-01` to `2025-05-31` (26 scenes) | Same Cloud Score+ pipeline for dry-season baseline | 10 |
| `s1_sar_2024_2025.tif` | `COPERNICUS/S1_GRD` | `2024-10-01` to `2025-05-31` (39 scenes) | `IW`, `VV+VH`, `DESCENDING` pass only; `.median()` in linear power ($10^{\mathrm{dB}/10}$) then converted back to dB | 2 |
| `esa_worldcover_2021.tif` | `ESA/WorldCover/v200` | `2021` baseline (1 mosaic) | Nearest-neighbor reprojection (used only as weak-supervision training prior & historical comparison) | 1 |

![Study Area Overview](outputs/figures/01_study_area_sensor_overview.png)

---

## 3. Feature Engineering & Olofsson Sampling Design

All 34 co-registered bands are constructed in [`src/features.py`](src/features.py) and saved to `data/processed/ahmedabad_features_34band.tif`:

- **Tier 1 — Post-Monsoon Optical (15 features, bands `0..14`):** 10 Sentinel-2 reflectance bands (`post_B2`–`post_B12`) + 5 indices (`post_NDVI`, `post_NDVI_re`, `post_MNDWI`, `post_NDBI`, `post_BSI`).
- **Tier 2 — Multi-Seasonal Optical (26 features, bands `0..25`):** Tier 1 + 5 pre-monsoon indices (`pre_NDVI`, `pre_NDVI_re`, `pre_MNDWI`, `pre_NDBI`, `pre_BSI`) + 6 seasonal deltas (`d_NDVI`, `d_NDVI_re`, `d_NDBI`, `d_BSI`, `d_B4`, `d_B11` = Post minus Pre).
- **SAR-Only (8 features, bands `26..33`):** `sar_VV_dB`, `sar_VH_dB`, `sar_VH_VV_ratio_dB = VH_dB - VV_dB`, linear-power `sar_NDPI`, and 4 symmetric `7 × 7` GLCM textures (`contrast`, `homogeneity`, `entropy`, `dissimilarity`) averaged over `0°, 45°, 90°, 135°`. Raw `sar_VV_dB` is clipped to `[-20.0, 2.0] dB` before 32-level quantization so `+31.45 dB` corner-reflector spikes do not compress texture contrast (verified numerically against `skimage.feature.graycomatrix` via `verify_glcm_against_skimage()`).
- **Optical + SAR (23 features):** Tier 1 (`0..14`) + SAR-Only (`26..33`).
- **Tier 3 — Full Multi-Seasonal + SAR (34 features, bands `0..33`):** All 34 bands combined.

### 5-Class Taxonomy, Imagery Vintage & WorldCover 2021 Disagreement Breakdown

1. `Water Bodies` (`N = 54` human-verified)
2. `Built-up / Impervious` (`N = 74`)
3. `Cropland / Agriculture` (`N = 47`)
4. `Tree Cover / Natural Scrub & Grass` (`N = 65`)
5. `Barren / Open Ground` (`N = 60`: bare soil, river sandbars, cleared construction earthworks, harvested fallow plots)

To avoid circular accuracy reporting on rule-filtered training polygons (`data/labels/ahmedabad_lulc_polygons.geojson`, `241` polygons / `5,833` pixels), we drew `300` stratified random points (`60` per mapped Tier 3 class, `>= 250 m` spacing, `>= 150 m` outside every training polygon) across the `5 × 5` spatial block grid (`data/labels/spatial_blocks.geojson`). A single annotator visually labeled all `300` points from `160 m × 160 m` sub-meter `Esri.WorldImagery` cutouts archived across six contact sheets (`outputs/figures/02_test_cutouts_sheet_01.png`–`06.png`).

- **Reference Imagery Capture Dates (`data/labels/independent_test_points.csv`):** Querying Esri World Imagery metadata at all `300` coordinates yields exact tile acquisition dates spanning **`2023-11-22` to `2026-05-16`** (median **`2026-01-27`**, `0.31–0.50 m` GSD across `Vivid Mosaic Metro`, `Vivid Advanced`, and `Vivid` tiles; `245 / 300` or `81.7%` captured between `2025-10-13` and `2026-05-16`). Thus, a 5–12 month temporal offset can exist between the `2024-10`–`2025-05` satellite composite and the high-resolution verification tile on rapidly changing parcels.
- **Sample-Level Disagreement vs. ESA WorldCover 2021 (`142 / 300 = 47.33%`):** Because the sample is Tier-3-stratified (`60` points per mapped class) rather than probability-proportional-to-area, `47.33%` measures sample-level disagreement rather than scene-wide land-cover change area. The exact `wc2021_class` vs. `human_verified_class` crosstab attributes those `142` disagreements to:
  - **`57 / 142` (`40.1%`) → `Barren / Open Ground`:** `36` from WC Cropland (primarily seasonal fallow-vs-cropland ambiguity and peri-urban open ground), `16` from WC Tree/Scrub, `5` from WC Built-up.
  - **`36 / 142` (`25.4%`) → `Water Bodies`:** `24` from WC Tree/Scrub, `10` from WC Cropland, `1` from WC Built-up, `1` from WC Barren (reflecting river/canal/reservoir boundary shifts, seasonal water extent, and WorldCover 2021 mapping omissions).
  - **`26 / 142` (`18.3%`) → `Tree Cover / Natural Scrub & Grass`:** `22` from WC Cropland, `4` from WC Built-up.
  - **`22 / 142` (`15.5%`) → `Built-up / Impervious`:** `9` from WC Cropland, `8` from WC Tree/Scrub, `5` from WC Barren (urban expansion/infill).
  - **`1 / 142` (`0.7%`) → `Cropland / Agriculture`:** `1` from WC Built-up.

![Spatial Blocks and Separability](outputs/figures/02_spatial_blocks_and_separability.png)

---

## 4. Weak-Supervision Ablation Results (`N = 300` Human-Verified Points)

Every model uses `RandomForestClassifier(n_estimators=300, max_depth=18, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=42)` trained on the `241` weakly-supervised polygons and evaluated on the `300` independent points via [`src/validation.py`](src/validation.py). Because test points are stratified by mapped Tier 3 classes (`60` per class), **Olofsson stratum-weighted OA** applies Tier 3 map area weights (`W_h`) to remove equal-sample over-representation of rare Water Bodies (`0.48%` of mapped area).

> **Main Negative/Diagnostic Finding:** Under weak-supervision training, **simpler single-season optical features (`Tier 1`, `66.33%` unweighted / `62.54%` stratum-weighted) outperformed the full multi-seasonal + SAR stack (`Tier 3`, `59.33%` unweighted / `55.49%` stratum-weighted)**.

### Overall Weak-Supervision Test Performance (`outputs/tables/01_ablation_overall_metrics.csv`)

| Model | Features | Unweighted OA (`N=300`) | Stratum-Weighted OA ± 95% CI | Cohen's Kappa | Macro-F1 | Macro-IoU |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 1 (Post-Monsoon Optical)** | 15 | **`66.33%`** | **`62.54% ± 5.94%`** | **`0.5815`** | **`0.6544`** | **`0.5100`** |
| **Optical + SAR (Post-Monsoon + SAR)** | 23 | `63.33%` | `61.26% ± 5.92%` | `0.5423` | `0.6348` | `0.4861` |
| **Tier 2 (Multi-Seasonal Optical)** | 26 | `61.67%` | `55.96% ± 6.00%` | `0.5206` | `0.6026` | `0.4654` |
| **Tier 3 (Full Multi-Seasonal + SAR)** | 34 | `59.33%` | `55.49% ± 5.74%` | `0.4917` | `0.5864` | `0.4467` |
| **SAR-Only (C-Band Backscatter + GLCM)** | 8 | `49.00%` | `49.24% ± 6.14%` | `0.3640` | `0.4974` | `0.3442` |

*(Note on cross-runtime reproducibility: unweighted OA, Kappa, Macro-F1, Macro-IoU, and Tier 3 exact Olofsson `55.49% ± 5.74%` come from the Colab `sklearn 1.6` execution; stratum-weighted OA for the other four models was computed locally under `sklearn 1.9.1`, where minor tie-breaking shifts `0–2` of `300` predictions relative to Colab.)*

### Class-Wise F1 & Producer's / User's Accuracy (`outputs/tables/02_ablation_classwise_metrics.csv`)

| Class (`N`) | Tier 1 F1 (`PA / UA`) | Optical + SAR F1 (`PA / UA`) | Tier 3 F1 (`PA / UA`) |
|---|---:|---:|---:|
| `1`: Water Bodies (`54`) | `0.8468` (`87.0% / 82.5%`) | `0.8545` (`87.0% / 83.9%`) | **`0.8772`** (`92.6% / 83.3%`) |
| `2`: Built-up / Impervious (`74`) | **`0.8493`** (`83.8% / 86.1%`) | `0.7313` (`66.2% / 81.7%`) | `0.7463` (`67.6% / 83.3%`) |
| `3`: Cropland / Agriculture (`47`) | **`0.5175`** (`78.7% / 38.5%`) | `0.4737` (`57.4% / 40.3%`) | `0.2991` (`34.0% / 26.7%`) |
| `4`: Tree Cover / Natural Scrub & Grass (`65`) | `0.6139` (`47.7% / 86.1%`) | **`0.6949`** (`63.1% / 77.4%`) | `0.5760` (`55.4% / 60.0%`) |
| `5`: Barren / Open Ground (`60`) | **`0.4444`** (`36.7% / 56.4%`) | `0.4194` (`43.3% / 40.6%`) | `0.4333` (`43.3% / 43.3%`) |

- **`Water Bodies` (`N = 54`):** Tier 3's F1 (`0.8772`) is only slightly above Tier 2 (`0.8673`), Optical + SAR (`0.8545`), and Tier 1 (`0.8468`), remaining well within binomial sampling noise (`±7–9%`) for `N = 54`.
- **`Built-up` Specular Confusion:** Adding SAR under weak supervision reduces Built-up Producer's Accuracy from `83.8%` (Tier 1) to `67.6%` (Tier 3), predicting `19 / 74` human-verified Built-up points (low-rise flat concrete roofs, wide asphalt, airport aprons) as `Barren / Open Ground` due to the `VV_dB < -10.5` training rule for barren land.
- **Dual-Edged Role of `sar_VV_dB`:** In permutation importance (`outputs/tables/04_tier3_permutation_importance.csv`), `sar_VV_dB` ranked `#2` (`0.07073 ± 0.01194` Macro-F1 drop) behind `post_MNDWI` (`0.11760 ± 0.01011`). While this reflects strong reliance on C-band backscatter—useful for separating flat tarmac or water from rough corner-reflecting blocks—under stale weak-supervision priors it degrades low-backscatter urban roofs into bare ground.

### Full 24-Row Paired McNemar & Stratified Bootstrap Tests (`outputs/tables/03_mcnemar_significance_tests.csv`)

Across all `24` paired comparisons (`6` model pairs × `4` evaluation subsets), the Bonferroni-corrected significance threshold is **`α_Bonferroni = 0.05 / 24 = 0.0021`**.

- **Only `1 / 24` comparisons survives Bonferroni correction:** `SAR-Only -> Tier 3` on `Changed Since WC 2021` (`N = 142`, `+19.72%`, `p = 9.02e-05`).
- **`Tier 1` vs. `Tier 3` on `Changed Since WC 2021` (`N = 142`):** `57.04%` vs. `58.45%` (`+1.41%`, `95% CI [-5.65%, +9.86%]`, exact `p = 0.8601`)—statistically indistinguishable.
- **`Tier 1` vs. `Tier 3` Overall (`N = 300`):** `-7.00%` drop (`p = 0.0220` uncorrected) does **not** survive Bonferroni correction (`α = 0.0021`), while `SAR-Only -> Tier 3` Overall (`+10.33%`, `p = 0.0035`) is Tier 3's strongest gain relative to the radar-only baseline.

| Comparison | Subset (`N`) | Acc A | Acc B | OA Gain (95% Bootstrap CI) | Net (`n01 - n10`) | Exact $p$-value | Bonferroni (`<0.0021`) |
|---|---|---:|---:|---:|---:|---:|:---:|
| `Tier 1 -> Tier 2` | Overall (`300`) | `66.33%` | `61.67%` | `-4.67%` (`[-9.01%, -0.33%]`) | `-14` | `0.0704` | No |
| `Tier 1 -> Tier 2` | Built-up + Barren (`134`) | `62.69%` | `59.70%` | `-2.99%` (`[-7.48%, +0.75%]`) | `-4` | `0.3438` | No |
| `Tier 1 -> Tier 2` | Cropland + Tree/Grass (`112`) | `60.71%` | `50.00%` | `-10.71%` (`[-21.43%, -0.89%]`) | `-12` | `0.0807` | No |
| `Tier 1 -> Tier 2` | Changed Since WC 2021 (`142`) | `57.04%` | `55.63%` | `-1.41%` (`[-7.75%, +4.93%]`) | `-2` | `0.8238` | No |
| `Tier 2 -> Tier 3` | Overall (`300`) | `61.67%` | `59.33%` | `-2.33%` (`[-6.33%, +1.67%]`) | `-7` | `0.3240` | No |
| `Tier 2 -> Tier 3` | Built-up + Barren (`134`) | `59.70%` | `56.72%` | `-2.99%` (`[-10.45%, +4.48%]`) | `-4` | `0.5847` | No |
| `Tier 2 -> Tier 3` | Cropland + Tree/Grass (`112`) | `50.00%` | `46.43%` | `-3.57%` (`[-8.04%, +0.00%]`) | `-4` | `0.2188` | No |
| `Tier 2 -> Tier 3` | Changed Since WC 2021 (`142`) | `55.63%` | `58.45%` | `+2.82%` (`[-2.11%, +8.45%]`) | `+4` | `0.4545` | No |
| `Tier 1 -> Optical + SAR` | Overall (`300`) | `66.33%` | `63.33%` | `-3.00%` (`[-8.00%, +1.67%]`) | `-9` | `0.2976` | No |
| `Tier 1 -> Optical + SAR` | Built-up + Barren (`134`) | `62.69%` | `55.97%` | `-6.72%` (`[-14.93%, +0.75%]`) | `-9` | `0.1496` | No |
| `Tier 1 -> Optical + SAR` | Cropland + Tree/Grass (`112`) | `60.71%` | `60.71%` | `0.00%` (`[-8.04%, +8.04%]`) | `0` | `1.0000` | No |
| `Tier 1 -> Optical + SAR` | Changed Since WC 2021 (`142`) | `57.04%` | `59.86%` | `+2.82%` (`[-3.52%, +9.86%]`) | `+4` | `0.5572` | No |
| `Optical + SAR -> Tier 3` | Overall (`300`) | `63.33%` | `59.33%` | `-4.00%` (`[-7.67%, -0.33%]`) | `-12` | `0.0730` | No |
| `Optical + SAR -> Tier 3` | Built-up + Barren (`134`) | `55.97%` | `56.72%` | `+0.75%` (`[+0.00%, +2.24%]`) | `+1` | `1.0000` | No |
| `Optical + SAR -> Tier 3` | Cropland + Tree/Grass (`112`) | `60.71%` | `46.43%` | `-14.29%` (`[-24.11%, -5.36%]`) | `-16` | `0.0090` | No |
| `Optical + SAR -> Tier 3` | Changed Since WC 2021 (`142`) | `59.86%` | `58.45%` | `-1.41%` (`[-5.63%, +2.82%]`) | `-2` | `0.7539` | No |
| `SAR-Only -> Tier 3` | Overall (`300`) | `49.00%` | `59.33%` | `+10.33%` (`[+4.67%, +16.67%]`) | `+31` | `0.0035` | No |
| `SAR-Only -> Tier 3` | Built-up + Barren (`134`) | `45.52%` | `56.72%` | `+11.19%` (`[+3.73%, +19.40%]`) | `+15` | `0.0107` | No |
| `SAR-Only -> Tier 3` | Cropland + Tree/Grass (`112`) | `50.89%` | `46.43%` | `-4.46%` (`[-16.96%, +8.04%]`) | `-5` | `0.5831` | No |
| `SAR-Only -> Tier 3` | Changed Since WC 2021 (`142`) | `38.73%` | `58.45%` | **`+19.72%`** (`[+11.97%, +28.87%]`) | **`+28`** | **`9.02e-05`** | **Yes** |
| `Tier 1 -> Tier 3` | Overall (`300`) | `66.33%` | `59.33%` | `-7.00%` (`[-12.33%, -1.33%]`) | `-21` | `0.0220` | No |
| `Tier 1 -> Tier 3` | Built-up + Barren (`134`) | `62.69%` | `56.72%` | `-5.97%` (`[-14.18%, +1.49%]`) | `-8` | `0.2005` | No |
| `Tier 1 -> Tier 3` | Cropland + Tree/Grass (`112`) | `60.71%` | `46.43%` | `-14.29%` (`[-25.00%, -4.46%]`) | `-16` | `0.0226` | No |
| `Tier 1 -> Tier 3` | Changed Since WC 2021 (`142`) | `57.04%` | `58.45%` | `+1.41%` (`[-5.65%, +9.86%]`) | `+2` | `0.8601` | No |

![Confusion Matrices](outputs/figures/03_ablation_confusion_matrices.png)

![Permutation Feature Importance](outputs/figures/03_permutation_importance.png)

---

## 5. Isolating Weak-Supervision Bias: Section 2B 5-Fold Spatial CV (`N = 300`)

Why did `Tier 1` beat `Tier 3` under weak supervision? Training polygons were conditioned on 2021 WorldCover masks (`wc == 50`, `wc == 40`, `wc in [10, 20]`) combined with strict optical/SAR endmember thresholds (`VV_dB > -8.5` for Built-up, `VV_dB < -10.5` for Barren, `d_NDVI > 0.18` for Cropland). With `47.33%` of sampled locations disagreeing with WorldCover 2021, adding seasonal and radar channels allowed the Random Forest to overfit stale 2021 boundaries.

To test this hypothesis without changing features or hyperparameters, **Section 2B** (`evaluate_human_verified_spatial_cv` in [`src/validation.py`](src/validation.py)) runs 5-fold `GroupKFold(groups=fold_id)` **trained and evaluated strictly on the 300 human-verified points** (`outputs/tables/06_human_labeled_spatial_cv.csv`):

| Model | Features | OOF OA (`N=300`) | Stratum-Weighted OOF OA ± 95% CI | Kappa | Macro-F1 | Macro-IoU |
|---|---:|---:|---:|---:|---:|---:|
| **SAR-Only (C-Band Backscatter + GLCM)** | 8 | `60.67%` | `55.55% ± 6.17%` | `0.5054` | `0.6000` | `0.4555` |
| **Tier 1 (Post-Monsoon Optical)** | 15 | `65.67%` | `62.43% ± 6.00%` | `0.5696` | `0.6259` | `0.4979` |
| **Tier 2 (Multi-Seasonal Optical)** | 26 | `68.33%` | `64.30% ± 6.01%` | `0.6027` | `0.6624` | `0.5295` |
| **Optical + SAR (Post-Monsoon + SAR)** | 23 | `69.33%` | `66.46% ± 5.91%` | `0.6150` | `0.6710` | `0.5338` |
| **Tier 3 (Full Multi-Seasonal + SAR)** | 34 | **`70.67%`** | **`67.37% ± 5.83%`** | **`0.6315`** | **`0.6845`** | **`0.5502`** |

Removing 2021 weak-supervision label noise reverses the ablation order completely: OOF accuracy rises monotonically from `SAR-Only` (`60.67%`) and `Tier 1` (`65.67%`) to `Tier 2` (`68.33%`), `Optical + SAR` (`69.33%`), and **`Tier 3` (`70.67%`, stratum-weighted `67.37% ± 5.83%`)**—a `+5.00%` OOF gain over `Tier 1` (`95% CI [+1.00%, +9.01%]`, McNemar exact `p = 0.0275`, `15` net errors fixed).

---

## 6. Olofsson (2014) Area-Adjusted Estimates & Methodological Limitations (`986.26 km²`)

Applying [`compute_olofsson_area_adjusted_metrics`](src/validation.py) to the weak-supervision Tier 3 error matrix and full-scene map proportions (`outputs/tables/05_olofsson_area_adjusted_statistics.csv`) yields an **Olofsson Area-Adjusted Overall Accuracy of `55.49% ± 5.74%` (`95% CI`)**:

| Land Cover Class | Map Weight (`W_h`) | Mapped Area (`km²`) | Unbiased Area ± 95% CI (`km²`) | Adjusted User's Acc | Adjusted Producer's Acc |
|---|---:|---:|---:|---:|---:|
| Water Bodies | `0.00477` | `4.70` | `16.79 ± 12.98` | `83.33% ± 9.51%` | `23.33% ± 18.14%` |
| Built-up / Impervious | `0.28903` | `285.06` | `311.85 ± 38.62` | `83.33% ± 9.51%` | `76.17% ± 7.03%` |
| Cropland / Agriculture | `0.25852` | `254.97` | `181.95 ± 47.82` | `26.67% ± 11.28%` | `37.37% ± 12.63%` |
| Tree Cover / Natural Scrub & Grass | `0.28295` | `279.06` | `277.12 ± 48.45` | `60.00% ± 12.50%` | `60.42% ± 8.86%` |
| Barren / Open Ground | `0.16474` | `162.47` | `198.55 ± 46.15` | `43.33% ± 12.64%` | `35.46% ± 9.95%` |

### Key Limitations
1. **Rare-Class Olofsson Area Instability (`Water Bodies`):** Because Water covers only `0.48%` (`4.70 km²`) of the Tier 3 map (`W_h = 0.00477`), `4` reference-water points falling inside larger non-water map strata inflate the unbiased water estimate to `16.79 ± 12.98 km²` (a **`±77%` relative 95% confidence interval**) and drop Producer's Accuracy to `23.33% ± 18.14%`. Rare-class Olofsson estimates at `N = 60` per stratum are inherently sensitive to single-point omissions in dominant strata.
2. **Single-Annotator & Temporal-Offset Uncertainty:** All `300` reference points were labeled by a single interpreter from static `Esri.WorldImagery` tiles (`2023-11-22` to `2026-05-16`). Harvested fallow cropland vs. barren ground is difficult to distinguish in single-date overhead cutouts without multi-year crop calendars or field verification, and peri-urban parcels can change within the 5–12 month gap between Sentinel acquisitions and Esri tile dates.
3. **Single-Orbit SAR Geometry:** Using only Sentinel-1 `DESCENDING` orbits ensures consistent incidence angle (`~30°–45°`) but leaves urban radar layover/shadow and smooth flat-roof specular reflection unresolved.

![Landmark Disagreement Audit](outputs/figures/03_landmark_disagreement_audit.png)

![Full Scene LULC Maps and Uncertainty](outputs/figures/03_lulc_maps_and_uncertainty.png)

---

## 7. Repository Layout & Reproduction

```text
Ahmedabad-LULC-Sensor-Fusion/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── features.py          # 34-band spectral, phenology, RLE GLCM & skimage unit test
│   └── validation.py        # Weak-supervision eval, Section 2B spatial CV, Olofsson (2014), McNemar+bootstrap
├── data/
│   ├── README.md            # GEE collections, EPSG:32643 grid & download instructions
│   ├── labels/
│   │   ├── spatial_blocks.geojson
│   │   ├── ahmedabad_lulc_polygons.geojson    # 241 weakly-supervised training polygons
│   │   ├── independent_test_points.csv        # 300 Tier-3-stratified points + Esri dates
│   │   └── independent_test_points.geojson    # Same 300 points in EPSG:32643
│   ├── raw/                 # (git-ignored GeoTIFFs from GEE)
│   └── processed/           # (git-ignored 34-band stack, LULC & entropy GeoTIFFs)
├── notebooks/
│   ├── 01_data_acquisition_and_preprocessing.ipynb
│   ├── 02_feature_engineering_and_labeling.ipynb
│   └── 03_ablation_modeling_and_validation.ipynb
└── outputs/
    ├── figures/             # 13 PNGs (<5 MB each), including 02_test_cutouts_sheet_01..06.png
    └── tables/              # CSV metrics (01..06), McNemar tests, importance & Olofsson estimates
```

### How to Run (Google Colab)
Each notebook detects Google Colab, clones/pulls this repository, mounts Google Drive (`MyDrive/Ahmedabad_LULC_Pipeline/data/{raw,processed}`), symlinks `data/raw` and `data/processed`, installs geospatial dependencies, and recomputes/overwrites all outputs fresh on every run:

1. Run `notebooks/01_data_acquisition_and_preprocessing.ipynb` (enter your `EE_PROJECT` when prompted to export `data/raw/*.tif`).
2. Run `notebooks/02_feature_engineering_and_labeling.ipynb` (verifies `verify_glcm_against_skimage()`, builds the 34-band stack, generates `ahmedabad_lulc_tier3.tif`, samples `300` Olofsson-stratified test points, and saves `02_test_cutouts_sheet_01.png`–`06.png`).
3. Ensure `human_verified_class` (`1..5`) is populated for all `300` rows in `data/labels/independent_test_points.csv`.
4. Run `notebooks/03_ablation_modeling_and_validation.ipynb` (evaluates all 5 models under weak supervision, runs Section 2B 5-fold human-labeled spatial CV, computes Olofsson area estimates, and exports `01`–`06` CSV tables and figures).
