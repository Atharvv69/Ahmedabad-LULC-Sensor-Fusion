# Data Dictionary & GEE Download Notes

This folder holds the local Earth Observation rasters for the Ahmedabad land cover study. Large GeoTIFF files under `data/raw/` and `data/processed/` are ignored by `.gitignore` and can be re-downloaded directly from Google Earth Engine (GEE) using `notebooks/01_data_acquisition_and_preprocessing.ipynb`.

## 1. Common Spatial Grid

All rasters share the same WGS 84 / UTM Zone 43N grid so pixel stacking and feature extraction have zero coordinate shift:

- **Geographic Bounding Box (WGS 84)**: `[72.42, 22.90, 72.72, 23.18]` (`lon_min, lat_min, lon_max, lat_max`)
- **CRS**: `EPSG:32643` (WGS 84 / UTM Zone 43N)
- **Pixel Size**: `10.0 m × 10.0 m` (`scale=10`)
- **Grid Alignment**: Projected UTM bounds are snapped outward to `10.0 m` multiples (`floor` on min, `ceil` on max), giving a `3153 × 3128` grid with affine transform `Affine(10.0, 0.0, 235340.0, 0.0, -10.0, 2565790.0)`.
- **Format**: `float32` GeoTIFF (`COMPRESS=LZW`, `TILED=YES`)

## 2. Raw Rasters (`data/raw/`)

### `s2_post_monsoon_2024.tif` — Post-Monsoon Sentinel-2 Surface Reflectance
- **GEE Collection**: `COPERNICUS/S2_SR_HARMONIZED`
- **Date Window**: `2024-10-01` to `2024-11-30` (exclusive end `2024-12-01` in `filterDate`)
- **Scene Filter**: `CLOUDY_PIXEL_PERCENTAGE < 40`
- **Cloud Masking**: Joined with `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` (`linkCollection(..., ['cs_cdf'])`), masking pixels with `cs_cdf < 0.65`
- **Bands (10)**: `B2`, `B3`, `B4`, `B5`, `B6`, `B7`, `B8`, `B8A`, `B11`, `B12`
- **Scaling & Composite**: Divided by `10000.0`, clipped to `[0.0, 1.0]`, reduced with `.median()`

### `s2_pre_monsoon_2025.tif` — Pre-Monsoon Dry Summer Sentinel-2 Surface Reflectance
- **GEE Collection**: `COPERNICUS/S2_SR_HARMONIZED`
- **Date Window**: `2025-04-01` to `2025-05-31` (exclusive end `2025-06-01` in `filterDate`)
- **Scene Filter & Cloud Masking**: Same as post-monsoon (`CLOUDY_PIXEL_PERCENTAGE < 40`, `cs_cdf >= 0.65`)
- **Bands (10)**: `B2`, `B3`, `B4`, `B5`, `B6`, `B7`, `B8`, `B8A`, `B11`, `B12`
- **Scaling & Composite**: Divided by `10000.0`, clipped to `[0.0, 1.0]`, reduced with `.median()`

### `s1_sar_2024_2025.tif` — Sentinel-1 C-Band SAR Backscatter
- **GEE Collection**: `COPERNICUS/S1_GRD`
- **Date Window**: `2024-10-01` to `2025-05-31` (exclusive end `2025-06-01` in `filterDate`)
- **Filters**: `instrumentMode == 'IW'`, `VV` and `VH` polarizations present, `orbitProperties_pass == 'DESCENDING'`
- **Aggregation**: Converted from dB to linear power ($10^{\mathrm{dB}/10}$) before pixel-wise `.median()`, then converted back to decibels ($10 \log_{10}(\text{linear\_median})$) to avoid downward bias from averaging in log space.
- **Bands (2)**: `VV_dB`, `VH_dB`

### `esa_worldcover_2021.tif` — ESA WorldCover 2021 Baseline
- **GEE Collection**: `ESA/WorldCover/v200` (`Map` band)
- **Resampling**: Nearest-neighbor onto the `EPSG:32643` 10 m grid
- **Use**: Auxiliary prior only during reference polygon sampling (never used directly as ground truth)

## 3. Re-Downloading the Raw Rasters

1. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Authenticate Earth Engine and set your registered Cloud project if needed:
   ```bash
   earthengine authenticate
   export EE_PROJECT=<your-gee-cloud-project-id>   # PowerShell: $env:EE_PROJECT="<id>"
   ```
3. Run the acquisition notebook:
   ```bash
   python -m nbconvert --to notebook --execute --inplace notebooks/01_data_acquisition_and_preprocessing.ipynb
   ```
