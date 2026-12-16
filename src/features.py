"""Physically justified spectral, multi-seasonal, and C-band SAR texture feature engineering.

Constructs a co-registered 34-band float32 feature stack over the canonical
Ahmedabad EPSG:32643 10 m grid:
  - Tier 1 (15): 10 Post-Monsoon Sentinel-2 bands + 5 spectral indices
  - Tier 2 (11): 5 Pre-Monsoon spectral indices + 6 seasonal phenology deltas
  - Tier 3  (8): 2 SAR backscatter channels + VH-VV ratio + linear NDPI + 4 GLCM textures
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from numpy.lib.stride_tricks import sliding_window_view

S2_BAND_ORDER: tuple[str, ...] = (
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B11",
    "B12",
)

INDEX_NAMES: tuple[str, ...] = ("NDVI", "NDVI_re", "MNDWI", "NDBI", "BSI")

TIER1_NAMES: tuple[str, ...] = (
    tuple(f"post_{b}" for b in S2_BAND_ORDER)
    + tuple(f"post_{idx}" for idx in INDEX_NAMES)
)

TIER2_NAMES: tuple[str, ...] = (
    tuple(f"pre_{idx}" for idx in INDEX_NAMES)
    + ("d_NDVI", "d_NDVI_re", "d_NDBI", "d_BSI", "d_B4", "d_B11")
)

TIER3_NAMES: tuple[str, ...] = (
    "sar_VV_dB",
    "sar_VH_dB",
    "sar_VH_VV_ratio_dB",
    "sar_NDPI",
    "sar_VV_glcm_contrast",
    "sar_VV_glcm_homogeneity",
    "sar_VV_glcm_entropy",
    "sar_VV_glcm_dissimilarity",
)

FEATURE_NAMES: tuple[str, ...] = TIER1_NAMES + TIER2_NAMES + TIER3_NAMES

_GLCM_SPEC_CACHE: dict[int, tuple[tuple[slice, slice, slice, slice, int, int], ...]] = {}


def safe_normalized_diff(
    num: np.ndarray,
    denom: np.ndarray,
    eps: float = 1e-6,
    clip_range: tuple[float, float] = (-1.0, 1.0),
) -> np.ndarray:
    """Compute bounded ratio `num / denom` with epsilon protection against zero denominators."""
    safe_denom = np.where(np.abs(denom) < eps, np.where(denom < 0, -eps, eps), denom)
    ratio = num.astype(np.float32) / safe_denom.astype(np.float32)
    return np.clip(ratio, clip_range[0], clip_range[1]).astype(np.float32)


def compute_optical_indices(
    s2_cube: np.ndarray,
    prefix: str,
    eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Compute 5 normalized optical indices from a 10-band Sentinel-2 cube (C, H, W).

    Band order expected: [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12].
    """
    if s2_cube.shape[0] != len(S2_BAND_ORDER):
        raise ValueError(f"Expected {len(S2_BAND_ORDER)} Sentinel-2 bands, got {s2_cube.shape[0]}.")

    b2 = s2_cube[0]
    b3 = s2_cube[1]
    b4 = s2_cube[2]
    b5 = s2_cube[3]
    b8 = s2_cube[6]
    b8a = s2_cube[7]
    b11 = s2_cube[8]

    ndvi = safe_normalized_diff(b8 - b4, b8 + b4, eps=eps)
    ndvi_re = safe_normalized_diff(b8a - b5, b8a + b5, eps=eps)
    mndwi = safe_normalized_diff(b3 - b11, b3 + b11, eps=eps)
    ndbi = safe_normalized_diff(b11 - b8, b11 + b8, eps=eps)
    bsi = safe_normalized_diff((b11 + b4) - (b8 + b2), (b11 + b4) + (b8 + b2), eps=eps)

    return {
        f"{prefix}_NDVI": ndvi,
        f"{prefix}_NDVI_re": ndvi_re,
        f"{prefix}_MNDWI": mndwi,
        f"{prefix}_NDBI": ndbi,
        f"{prefix}_BSI": bsi,
    }


def quantize_sar_vv(
    vv_db: np.ndarray,
    clip_min: float = -20.0,
    clip_max: float = 2.0,
    levels: int = 32,
) -> np.ndarray:
    """Clip extreme corner-reflector VV_dB outliers and quantize uniformly to [0, levels - 1]."""
    clipped = np.clip(vv_db, clip_min, clip_max)
    scaled = (clipped - clip_min) / (clip_max - clip_min)
    return np.clip(np.floor(scaled * levels), 0, levels - 1).astype(np.uint8)


def _box_mean_integral(arr: np.ndarray, win_h: int, win_w: int) -> np.ndarray:
    """Compute exact 2D sliding window mean via double-precision integral image."""
    cs = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    np.cumsum(arr, axis=0, out=cs[1:, 1:])
    np.cumsum(cs[1:, 1:], axis=1, out=cs[1:, 1:])
    sums = cs[win_h:, win_w:] - cs[:-win_h, win_w:] - cs[win_h:, :-win_w] + cs[:-win_h, :-win_w]
    return (sums / float(win_h * win_w)).astype(np.float32)


def _glcm_direction_specs(win: int) -> tuple[tuple[slice, slice, slice, slice, int, int], ...]:
    """Return slice specifications for distance-1 offsets at 0, 45, 90, and 135 degrees."""
    if win not in _GLCM_SPEC_CACHE:
        _GLCM_SPEC_CACHE[win] = (
            (slice(None), slice(None, -1), slice(None), slice(1, None), win, win - 1),
            (slice(1, None), slice(None, -1), slice(None, -1), slice(1, None), win - 1, win - 1),
            (slice(1, None), slice(None), slice(None, -1), slice(None), win - 1, win),
            (slice(1, None), slice(1, None), slice(None, -1), slice(None, -1), win - 1, win - 1),
        )
    return _GLCM_SPEC_CACHE[win]


def _compute_glcm_single_direction(
    q_pad: np.ndarray,
    spec: tuple[slice, slice, slice, slice, int, int],
    window_size: int,
    levels: int,
    strip_rows: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetric distance-1 GLCM metrics for one direction over the full grid."""
    pad_r = window_size // 2
    height = q_pad.shape[0] - 2 * pad_r
    width = q_pad.shape[1] - 2 * pad_r
    r0, c0, r1, c1, win_h, win_w = spec

    a = q_pad[r0, c0]
    b = q_pad[r1, c1]
    diff = np.abs(a - b).astype(np.float32)
    diff2 = diff * diff
    hom = 1.0 / (1.0 + diff2)

    contrast_dir = _box_mean_integral(diff2, win_h, win_w)
    dissim_dir = _box_mean_integral(diff, win_h, win_w)
    hom_dir = _box_mean_integral(hom, win_h, win_w)

    # Encode unordered pairs {min(a, b), max(a, b)} so diagonal pairs (a == b) satisfy code % (levels + 1) == 0.
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    ucode = (lo * levels + hi).astype(np.uint16)
    diag_mod = levels + 1

    k_pairs = win_h * win_w
    c_vals = np.arange(k_pairs + 1, dtype=np.float64)
    lut_diag = np.zeros(k_pairs + 1, dtype=np.float64)
    lut_off = np.zeros(k_pairs + 1, dtype=np.float64)
    lut_diag[1:] = -(c_vals[1:] / k_pairs) * np.log2(c_vals[1:] / k_pairs)
    lut_off[1:] = -(c_vals[1:] / k_pairs) * np.log2(c_vals[1:] / (2.0 * k_pairs))

    entropy_dir = np.empty((height, width), dtype=np.float32)
    for y_start in range(0, height, strip_rows):
        y_end = min(height, y_start + strip_rows)
        pairs = (
            sliding_window_view(ucode[y_start : y_end + win_h - 1, :], (win_h, win_w))
            .reshape(-1, k_pairs)
            .copy()
        )
        pairs.sort(axis=1)
        n_win = pairs.shape[0]

        is_start = np.ones((n_win, k_pairs), dtype=bool)
        is_start[:, 1:] = pairs[:, 1:] != pairs[:, :-1]
        pos = np.flatnonzero(is_start.ravel())

        run_len = np.empty(pos.size, dtype=np.int32)
        run_len[:-1] = pos[1:] - pos[:-1]
        run_len[-1] = n_win * k_pairs - pos[-1]

        is_diag = (pairs.ravel()[pos] % diag_mod) == 0
        weights = np.where(is_diag, lut_diag[run_len], lut_off[run_len])
        row_ids = pos // k_pairs
        ent = np.bincount(row_ids, weights=weights, minlength=n_win).astype(np.float32)
        entropy_dir[y_start:y_end, :] = ent.reshape(y_end - y_start, width)

    return contrast_dir, hom_dir, entropy_dir, dissim_dir


def compute_glcm_textures(
    vv_db: np.ndarray,
    window_size: int = 7,
    levels: int = 32,
    clip_min: float = -20.0,
    clip_max: float = 2.0,
    max_workers: int = 4,
) -> dict[str, np.ndarray]:
    """Compute 4-direction averaged symmetric GLCM textures over clipped/quantized VV_dB."""
    if window_size % 2 == 0 or window_size < 3:
        raise ValueError(f"window_size must be an odd integer >= 3, got {window_size}.")

    quantized = quantize_sar_vv(vv_db, clip_min=clip_min, clip_max=clip_max, levels=levels)
    pad_r = window_size // 2
    q_pad = np.pad(quantized, pad_r, mode="edge").astype(np.int32)
    specs = _glcm_direction_specs(window_size)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(
            pool.map(
                lambda s: _compute_glcm_single_direction(q_pad, s, window_size, levels),
                specs,
            )
        )

    contrast = sum(r[0] for r in results) / 4.0
    homogeneity = sum(r[1] for r in results) / 4.0
    entropy = sum(r[2] for r in results) / 4.0
    dissimilarity = sum(r[3] for r in results) / 4.0

    return {
        "sar_VV_glcm_contrast": contrast.astype(np.float32),
        "sar_VV_glcm_homogeneity": homogeneity.astype(np.float32),
        "sar_VV_glcm_entropy": entropy.astype(np.float32),
        "sar_VV_glcm_dissimilarity": dissimilarity.astype(np.float32),
    }


def compute_sar_features(
    vv_db: np.ndarray,
    vh_db: np.ndarray,
    clip_min: float = -20.0,
    clip_max: float = 2.0,
    levels: int = 32,
    window_size: int = 7,
) -> tuple[dict[str, np.ndarray], float]:
    """Compute Tier 3 C-band SAR backscatter, polarization, and GLCM texture features."""
    vv_f = vv_db.astype(np.float32)
    vh_f = vh_db.astype(np.float32)
    vh_vv_ratio_db = (vh_f - vv_f).astype(np.float32)

    vv_lin = np.power(10.0, vv_f / 10.0, dtype=np.float32)
    vh_lin = np.power(10.0, vh_f / 10.0, dtype=np.float32)
    ndpi = safe_normalized_diff(vv_lin - vh_lin, vv_lin + vh_lin, eps=1e-12)

    t0 = time.perf_counter()
    glcm = compute_glcm_textures(
        vv_f,
        window_size=window_size,
        levels=levels,
        clip_min=clip_min,
        clip_max=clip_max,
    )
    glcm_elapsed = time.perf_counter() - t0

    features = {
        "sar_VV_dB": vv_f,
        "sar_VH_dB": vh_f,
        "sar_VH_VV_ratio_dB": vh_vv_ratio_db,
        "sar_NDPI": ndpi,
        **glcm,
    }
    return features, glcm_elapsed


def _verify_alignment(paths: Sequence[Path]) -> dict:
    """Assert identical shape, CRS, affine transform, and float32 dtype across inputs."""
    ref_meta = None
    for path in paths:
        with rasterio.open(path) as src:
            meta = {
                "height": src.height,
                "width": src.width,
                "crs": src.crs,
                "transform": src.transform,
                "dtype": set(src.dtypes),
            }
            if meta["dtype"] != {"float32"}:
                raise ValueError(f"{path.name} has non-float32 dtypes: {meta['dtype']}")
            if ref_meta is None:
                ref_meta = meta
            else:
                if (
                    meta["height"] != ref_meta["height"]
                    or meta["width"] != ref_meta["width"]
                    or meta["crs"] != ref_meta["crs"]
                    or meta["transform"] != ref_meta["transform"]
                ):
                    raise ValueError(f"Grid alignment mismatch for {path.name}: {meta} != {ref_meta}")
    return ref_meta


def build_feature_stack(
    raw_dir: Path,
    out_path: Path,
    vv_clip_min: float = -20.0,
    vv_clip_max: float = 2.0,
    glcm_levels: int = 32,
    glcm_window: int = 7,
) -> dict:
    """Build and persist the full 34-band float32 feature stack GeoTIFF."""
    t_total = time.perf_counter()
    post_path = raw_dir / "s2_post_monsoon_2024.tif"
    pre_path = raw_dir / "s2_pre_monsoon_2025.tif"
    sar_path = raw_dir / "s1_sar_2024_2025.tif"
    ref_meta = _verify_alignment([post_path, pre_path, sar_path])

    height, width = ref_meta["height"], ref_meta["width"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.tif")

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(FEATURE_NAMES),
        "dtype": "float32",
        "crs": ref_meta["crs"],
        "transform": ref_meta["transform"],
        "compress": "LZW",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "nodata": np.nan,
    }

    feature_map: dict[str, np.ndarray] = {}

    # Tier 1: Post-Monsoon bands + indices
    with rasterio.open(post_path) as src_post:
        post_cube = src_post.read()
    for idx, bname in enumerate(S2_BAND_ORDER):
        feature_map[f"post_{bname}"] = post_cube[idx]
    post_indices = compute_optical_indices(post_cube, prefix="post")
    feature_map.update(post_indices)
    post_b4 = post_cube[2].copy()
    post_b11 = post_cube[8].copy()
    del post_cube

    # Tier 2: Pre-Monsoon indices + seasonal deltas
    with rasterio.open(pre_path) as src_pre:
        pre_cube = src_pre.read()
    pre_indices = compute_optical_indices(pre_cube, prefix="pre")
    feature_map.update(pre_indices)
    pre_b4 = pre_cube[2].copy()
    pre_b11 = pre_cube[8].copy()
    del pre_cube

    feature_map["d_NDVI"] = (feature_map["post_NDVI"] - feature_map["pre_NDVI"]).astype(np.float32)
    feature_map["d_NDVI_re"] = (feature_map["post_NDVI_re"] - feature_map["pre_NDVI_re"]).astype(np.float32)
    feature_map["d_NDBI"] = (feature_map["post_NDBI"] - feature_map["pre_NDBI"]).astype(np.float32)
    feature_map["d_BSI"] = (feature_map["post_BSI"] - feature_map["pre_BSI"]).astype(np.float32)
    feature_map["d_B4"] = (post_b4 - pre_b4).astype(np.float32)
    feature_map["d_B11"] = (post_b11 - pre_b11).astype(np.float32)
    del post_b4, post_b11, pre_b4, pre_b11

    # Tier 3: C-band SAR backscatter & GLCM texture
    with rasterio.open(sar_path) as src_sar:
        vv_db = src_sar.read(1)
        vh_db = src_sar.read(2)
    sar_features, glcm_seconds = compute_sar_features(
        vv_db,
        vh_db,
        clip_min=vv_clip_min,
        clip_max=vv_clip_max,
        levels=glcm_levels,
        window_size=glcm_window,
    )
    feature_map.update(sar_features)
    del vv_db, vh_db

    # Write band-by-band to keep peak memory overhead minimal and assert zero NaN/Inf
    summary_rows = []
    with rasterio.open(tmp_path, "w", **profile) as dst:
        for band_idx, fname in enumerate(FEATURE_NAMES, start=1):
            arr = feature_map[fname]
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            nan_cnt = int(np.isnan(arr).sum())
            inf_cnt = int(np.isinf(arr).sum())
            if nan_cnt > 0 or inf_cnt > 0:
                raise ValueError(f"Feature {fname} contains non-finite values (NaN={nan_cnt}, Inf={inf_cnt}).")

            p05, p50, p95 = np.percentile(arr, [5.0, 50.0, 95.0])
            summary_rows.append(
                {
                    "band": band_idx,
                    "feature": fname,
                    "tier": "Tier 1" if fname in TIER1_NAMES else ("Tier 2" if fname in TIER2_NAMES else "Tier 3"),
                    "min": float(np.min(arr)),
                    "p05": float(p05),
                    "median": float(p50),
                    "p95": float(p95),
                    "max": float(np.max(arr)),
                    "nan_count": nan_cnt,
                    "inf_count": inf_cnt,
                }
            )
            dst.write(arr, band_idx)
            dst.set_band_description(band_idx, fname)

    tmp_path.replace(out_path)

    total_seconds = time.perf_counter() - t_total
    return {
        "out_path": str(out_path),
        "size_mb": out_path.stat().st_size / (1024 ** 2),
        "glcm_seconds": glcm_seconds,
        "total_seconds": total_seconds,
        "summary": summary_rows,
    }


def verify_glcm_against_skimage(patch_size: int = 64, seed: int = 42) -> dict[str, float]:
    """Verify compute_glcm_textures matches skimage.feature.graycomatrix on synthetic VV_dB with +25 dB outliers."""
    from skimage.feature import graycomatrix, graycoprops

    rng = np.random.default_rng(seed)
    vv_db = rng.uniform(-22.0, 2.0, size=(patch_size, patch_size)).astype(np.float32)
    # Inject extreme metallic corner-reflector spikes (+25 dB) across ~5% of pixels
    outlier_mask = rng.random(size=(patch_size, patch_size)) < 0.05
    vv_db[outlier_mask] = np.float32(25.0)

    vec_out = compute_glcm_textures(
        vv_db,
        window_size=7,
        levels=32,
        clip_min=-20.0,
        clip_max=2.0,
        max_workers=2,
    )
    quantized = quantize_sar_vv(vv_db, clip_min=-20.0, clip_max=2.0, levels=32)

    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    ref_contrast = np.zeros((patch_size - 6, patch_size - 6), dtype=np.float32)
    ref_homogeneity = np.zeros((patch_size - 6, patch_size - 6), dtype=np.float32)
    ref_dissimilarity = np.zeros((patch_size - 6, patch_size - 6), dtype=np.float32)
    ref_entropy = np.zeros((patch_size - 6, patch_size - 6), dtype=np.float32)

    for r in range(3, patch_size - 3):
        for c in range(3, patch_size - 3):
            patch = quantized[r - 3 : r + 4, c - 3 : c + 4]
            glcm = graycomatrix(
                patch,
                distances=[1],
                angles=angles,
                levels=32,
                symmetric=True,
                normed=True,
            )
            ir, ic = r - 3, c - 3
            ref_contrast[ir, ic] = float(graycoprops(glcm, "contrast")[0].mean())
            ref_homogeneity[ir, ic] = float(graycoprops(glcm, "homogeneity")[0].mean())
            ref_dissimilarity[ir, ic] = float(graycoprops(glcm, "dissimilarity")[0].mean())
            probs = glcm[:, :, 0, :]
            pos = probs > 0.0
            ent_dirs = -np.sum(
                np.where(pos, probs * np.log2(np.where(pos, probs, 1.0)), 0.0),
                axis=(0, 1),
            )
            ref_entropy[ir, ic] = float(ent_dirs.mean())

    sl = (slice(3, patch_size - 3), slice(3, patch_size - 3))
    checks = {
        "contrast": (vec_out["sar_VV_glcm_contrast"][sl], ref_contrast),
        "homogeneity": (vec_out["sar_VV_glcm_homogeneity"][sl], ref_homogeneity),
        "entropy": (vec_out["sar_VV_glcm_entropy"][sl], ref_entropy),
        "dissimilarity": (vec_out["sar_VV_glcm_dissimilarity"][sl], ref_dissimilarity),
    }

    max_abs_err = {}
    for name, (got, ref) in checks.items():
        err = float(np.max(np.abs(got - ref)))
        assert np.allclose(got, ref, atol=1e-5), f"GLCM mismatch on {name}: max_abs_err={err:.3e}"
        max_abs_err[name] = err

    return max_abs_err

