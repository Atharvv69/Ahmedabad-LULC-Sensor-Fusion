"""Spatial cross-validation, statistical testing, and chunked full-scene inference utilities.

Implements controlled 5-fold GroupKFold evaluation, out-of-fold permutation
feature importance, McNemar's paired significance testing, and memory-safe
full-scene Random Forest prediction with Shannon entropy uncertainty mapping.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from statsmodels.stats.contingency_tables import mcnemar

CLASS_NAMES: dict[int, str] = {
    1: "Water Bodies",
    2: "Built-up / Impervious",
    3: "Cropland / Agriculture",
    4: "Tree Cover / Natural Scrub & Grass",
    5: "Barren / Open Ground",
}

ABLATION_CONFIGS: dict[str, list[int]] = {
    "Tier 1 (Post-Monsoon Optical)": list(range(0, 15)),
    "Tier 2 (Multi-Seasonal Optical)": list(range(0, 26)),
    "SAR-Only (C-Band Backscatter + GLCM)": list(range(26, 34)),
    "Optical + SAR (Post-Monsoon + SAR)": list(range(0, 15)) + list(range(26, 34)),
    "Tier 3 (Full Multi-Seasonal + SAR)": list(range(0, 34)),
}


def evaluate_spatial_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    polygon_ids: np.ndarray,
    feature_names: Sequence[str],
    rf_params: dict[str, Any],
    compute_perm_importance: bool = True,
    perm_repeats: int = 10,
) -> dict[str, Any]:
    """Run 5-fold spatial GroupKFold CV and compute pixel, polygon, and OOF importance metrics."""
    classes = np.sort(np.unique(y))
    n_samples = len(y)
    n_classes = len(classes)
    oof_pred = np.empty(n_samples, dtype=y.dtype)
    oof_proba = np.empty((n_samples, n_classes), dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    fold_importances: list[np.ndarray] = []

    t0 = time.perf_counter()
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        clf = RandomForestClassifier(**rf_params)
        clf.fit(X[train_idx], y[train_idx])
        oof_pred[val_idx] = clf.predict(X[val_idx])
        oof_proba[val_idx] = clf.predict_proba(X[val_idx])

        if compute_perm_importance:
            perm = permutation_importance(
                clf,
                X[val_idx],
                y[val_idx],
                scoring="f1_macro",
                n_repeats=perm_repeats,
                random_state=rf_params.get("random_state", 42),
                n_jobs=rf_params.get("n_jobs", -1),
            )
            fold_importances.append(perm.importances_mean)

    cv_seconds = time.perf_counter() - t0

    # Pixel-level OOF metrics
    pixel_oa = float(accuracy_score(y, oof_pred))
    kappa = float(cohen_kappa_score(y, oof_pred))
    macro_f1 = float(f1_score(y, oof_pred, average="macro"))
    weighted_f1 = float(f1_score(y, oof_pred, average="weighted"))
    macro_iou = float(jaccard_score(y, oof_pred, average="macro"))

    producers_acc = recall_score(y, oof_pred, labels=classes, average=None)
    users_acc = precision_score(y, oof_pred, labels=classes, average=None)
    per_class_f1 = f1_score(y, oof_pred, labels=classes, average=None)
    per_class_iou = jaccard_score(y, oof_pred, labels=classes, average=None)
    cm = confusion_matrix(y, oof_pred, labels=classes)

    # Polygon-level OOF accuracy (probability-averaged / majority vote per polygon_id)
    poly_df = pd.DataFrame(oof_proba, columns=[f"p_{c}" for c in classes])
    poly_df["polygon_id"] = polygon_ids
    poly_df["y_true"] = y
    poly_agg = poly_df.groupby("polygon_id", sort=True).agg(
        {
            "y_true": "first",
            **{f"p_{c}": "mean" for c in classes},
        }
    )
    proba_cols = [f"p_{c}" for c in classes]
    poly_pred = classes[np.argmax(poly_agg[proba_cols].to_numpy(), axis=1)]
    poly_true = poly_agg["y_true"].to_numpy()
    polygon_oa = float(accuracy_score(poly_true, poly_pred))
    polygon_macro_f1 = float(f1_score(poly_true, poly_pred, average="macro"))

    class_rows = []
    for idx, cid in enumerate(classes):
        class_rows.append(
            {
                "class_id": int(cid),
                "class_name": CLASS_NAMES.get(int(cid), str(cid)),
                "support_pixels": int((y == cid).sum()),
                "producers_acc": float(producers_acc[idx]),
                "users_acc": float(users_acc[idx]),
                "f1_score": float(per_class_f1[idx]),
                "iou": float(per_class_iou[idx]),
            }
        )

    perm_df = None
    if compute_perm_importance and fold_importances:
        imp_mat = np.vstack(fold_importances)  # (5, n_features)
        perm_df = pd.DataFrame(
            {
                "feature": list(feature_names),
                "importance_mean": imp_mat.mean(axis=0),
                "importance_std": imp_mat.std(axis=0, ddof=1),
            }
        ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return {
        "overall": {
            "n_features": len(feature_names),
            "n_pixels": n_samples,
            "n_polygons": len(poly_agg),
            "pixel_oa": pixel_oa,
            "polygon_oa": polygon_oa,
            "polygon_macro_f1": polygon_macro_f1,
            "kappa": kappa,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_iou": macro_iou,
            "cv_seconds": cv_seconds,
        },
        "classwise": pd.DataFrame(class_rows),
        "confusion_matrix": cm,
        "classes": classes,
        "oof_pred": oof_pred,
        "oof_proba": oof_proba,
        "poly_true": poly_true,
        "poly_pred": poly_pred,
        "perm_importance": perm_df,
    }


def run_mcnemar_comparison(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    label_a: str,
    label_b: str,
    subset_name: str = "Overall",
) -> dict[str, Any]:
    """Perform paired McNemar significance test comparing OOF predictions of two models."""
    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true

    n11 = int((correct_a & correct_b).sum())
    n10 = int((correct_a & ~correct_b).sum())
    n01 = int((~correct_a & correct_b).sum())
    n00 = int((~correct_a & ~correct_b).sum())

    table = np.array([[n11, n10], [n01, n00]], dtype=int)
    discordant = n10 + n01
    if discordant == 0:
        chi2_stat = 0.0
        p_chi2 = 1.0
        p_exact = 1.0
    else:
        res_chi2 = mcnemar(table, exact=False, correction=True)
        res_exact = mcnemar(table, exact=True)
        chi2_stat = float(res_chi2.statistic)
        p_chi2 = float(res_chi2.pvalue)
        p_exact = float(res_exact.pvalue)

    acc_a = float(correct_a.mean())
    acc_b = float(correct_b.mean())

    return {
        "subset": subset_name,
        "comparison": f"{label_a} -> {label_b}",
        "n_samples": int(len(y_true)),
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_gain": acc_b - acc_a,
        "n11_both_correct": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_wrong": n00,
        "net_error_reduction": n01 - n10,
        "mcnemar_chi2": chi2_stat,
        "p_value_chi2": p_chi2,
        "p_value_exact": p_exact,
    }


def predict_full_scene_chunked(
    feature_tif_path: Path,
    model: RandomForestClassifier,
    feature_indices: Sequence[int],
    output_class_tif: Path,
    output_entropy_tif: Path,
    chunk_rows: int = 512,
) -> dict[str, Any]:
    """Predict full-scene class labels (uint8) and normalized Shannon entropy (float32) in chunks."""
    t0 = time.perf_counter()
    output_class_tif.parent.mkdir(parents=True, exist_ok=True)
    output_entropy_tif.parent.mkdir(parents=True, exist_ok=True)

    classes = np.asarray(model.classes_, dtype=np.uint8)
    n_classes = len(classes)
    log2_k = float(np.log2(n_classes))
    band_indexes_1based = [int(i) + 1 for i in feature_indices]

    tmp_class = output_class_tif.with_suffix(".tmp.tif")
    tmp_ent = output_entropy_tif.with_suffix(".tmp.tif")

    class_counts = np.zeros(int(classes.max()) + 1, dtype=np.int64)
    ent_sum = 0.0
    ent_sq_sum = 0.0
    ent_max = 0.0
    total_px = 0

    with rasterio.open(feature_tif_path, "r") as src:
        height, width = src.height, src.width
        total_px = height * width
        base_profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "crs": src.crs,
            "transform": src.transform,
            "compress": "LZW",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }

        with (
            rasterio.open(tmp_class, "w", dtype="uint8", nodata=0, **base_profile) as dst_cls,
            rasterio.open(tmp_ent, "w", dtype="float32", nodata=np.nan, **base_profile) as dst_ent,
        ):
            dst_cls.set_band_description(1, "lulc_class")
            dst_ent.set_band_description(1, "shannon_entropy_norm")

            for r0 in range(0, height, chunk_rows):
                ch = min(chunk_rows, height - r0)
                win = Window(0, r0, width, ch)
                cube = src.read(indexes=band_indexes_1based, window=win)
                X_chunk = np.moveaxis(cube, 0, -1).reshape(-1, len(band_indexes_1based))

                proba = model.predict_proba(X_chunk)
                pred_cls = classes[np.argmax(proba, axis=1)].reshape(ch, width)

                # Normalized Shannon entropy in [0, 1]
                pos = proba > 0.0
                ent = np.zeros(proba.shape[0], dtype=np.float64)
                # Compute -sum p * log2(p) safely without log(0)
                p_safe = np.where(pos, proba, 1.0)
                ent = -np.sum(np.where(pos, proba * np.log2(p_safe), 0.0), axis=1) / log2_k
                ent_f32 = np.clip(ent, 0.0, 1.0).astype(np.float32).reshape(ch, width)

                dst_cls.write(pred_cls, 1, window=win)
                dst_ent.write(ent_f32, 1, window=win)

                class_counts += np.bincount(pred_cls.ravel(), minlength=len(class_counts))
                ent_f64 = ent_f32.astype(np.float64)
                ent_sum += float(ent_f64.sum())
                ent_sq_sum += float((ent_f64 * ent_f64).sum())
                ent_max = max(ent_max, float(ent_f32.max()))

    tmp_class.replace(output_class_tif)
    tmp_ent.replace(output_entropy_tif)

    ent_mean = ent_sum / total_px
    ent_std = float(np.sqrt(max(0.0, (ent_sq_sum / total_px) - (ent_mean ** 2))))
    elapsed = time.perf_counter() - t0

    return {
        "class_counts": {int(c): int(class_counts[c]) for c in classes},
        "entropy_mean": float(ent_mean),
        "entropy_std": ent_std,
        "entropy_max": ent_max,
        "elapsed_seconds": elapsed,
    }


def evaluate_on_independent_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    rf_params: dict[str, Any],
    compute_perm_importance: bool = False,
    perm_repeats: int = 10,
) -> dict[str, Any]:
    """Train on weakly-supervised polygons and evaluate exclusively on independent test points."""
    classes = np.sort(np.unique(y_test))
    t0 = time.perf_counter()
    clf = RandomForestClassifier(**rf_params)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    fit_eval_seconds = time.perf_counter() - t0

    oa = float(accuracy_score(y_test, y_pred))
    kappa = float(cohen_kappa_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    macro_iou = float(jaccard_score(y_test, y_pred, average="macro"))

    producers_acc = recall_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    users_acc = precision_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    per_class_f1 = f1_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    per_class_iou = jaccard_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    class_rows = [
        {
            "class_id": int(cid),
            "class_name": CLASS_NAMES.get(int(cid), str(cid)),
            "support_points": int((y_test == cid).sum()),
            "producers_acc": float(producers_acc[idx]),
            "users_acc": float(users_acc[idx]),
            "f1_score": float(per_class_f1[idx]),
            "iou": float(per_class_iou[idx]),
        }
        for idx, cid in enumerate(classes)
    ]

    perm_df = None
    if compute_perm_importance:
        perm = permutation_importance(
            clf,
            X_test,
            y_test,
            scoring="f1_macro",
            n_repeats=perm_repeats,
            random_state=rf_params.get("random_state", 42),
            n_jobs=rf_params.get("n_jobs", -1),
        )
        perm_df = (
            pd.DataFrame(
                {
                    "feature": list(feature_names),
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )

    return {
        "overall": {
            "n_features": len(feature_names),
            "n_train_pixels": int(len(y_train)),
            "n_test_points": int(len(y_test)),
            "test_oa": oa,
            "kappa": kappa,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_iou": macro_iou,
            "elapsed_seconds": fit_eval_seconds,
        },
        "classwise": pd.DataFrame(class_rows),
        "confusion_matrix": cm,
        "classes": classes,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "model": clf,
        "perm_importance": perm_df,
    }


def compute_olofsson_area_adjusted_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    map_area_km2: dict[int, float],
) -> dict[str, Any]:
    """Compute Olofsson et al. (2014) area-weighted error matrix, unbiased areas (+/- 95% CI), and accuracies."""
    classes = sorted(map_area_km2.keys())
    q = len(classes)
    total_area = float(sum(map_area_km2[c] for c in classes))
    weights = np.array([map_area_km2[c] / total_area for c in classes], dtype=np.float64)

    # Rows = mapped class (y_pred), Columns = reference class (y_true)
    cm_counts = confusion_matrix(y_pred, y_true, labels=classes).astype(np.float64)
    row_totals = cm_counts.sum(axis=1)
    safe_row_totals = np.where(row_totals > 0, row_totals, 1.0)
    row_props = cm_counts / safe_row_totals[:, None]

    # Area-weighted error matrix p_ij = W_i * (n_ij / n_i.)
    p_mat = weights[:, None] * row_props
    col_props = p_mat.sum(axis=0)  # Unbiased reference proportions p_.j

    # Users accuracy U_i = n_ii / n_i. and variance
    u_acc = np.diag(row_props)
    denom_u = np.maximum(row_totals - 1.0, 1.0)
    var_u = np.where(row_totals > 1, u_acc * (1.0 - u_acc) / denom_u, 0.0)
    se_u = np.sqrt(var_u)

    # Overall accuracy O = sum_j p_jj and variance
    oa = float(np.trace(p_mat))
    var_oa = float(np.sum((weights ** 2) * var_u))
    se_oa = float(np.sqrt(max(0.0, var_oa)))

    # Standard error of unbiased area proportions S(p_.j) (Olofsson Eq. 10)
    var_p_col = np.sum(
        (weights[:, None] ** 2) * row_props * (1.0 - row_props) / denom_u[:, None],
        axis=0,
    )
    se_p_col = np.sqrt(np.maximum(0.0, var_p_col))
    unbiased_area_km2 = total_area * col_props
    area_se_km2 = total_area * se_p_col
    area_ci95_km2 = 1.96 * area_se_km2

    # Producer's accuracy P_j = p_jj / p_.j and variance (Olofsson Eq. 3 & Eq. 7)
    safe_col_props = np.where(col_props > 0, col_props, 1.0)
    p_acc = np.where(col_props > 0, np.diag(p_mat) / safe_col_props, 0.0)
    se_p = np.zeros(q, dtype=np.float64)
    for j in range(q):
        if col_props[j] <= 0:
            continue
        term_diag = (weights[j] ** 2) * ((1.0 - p_acc[j]) ** 2) * var_u[j]
        off_mask = np.arange(q) != j
        term_off = (p_acc[j] ** 2) * np.sum(
            (weights[off_mask] ** 2)
            * row_props[off_mask, j]
            * (1.0 - row_props[off_mask, j])
            / denom_u[off_mask]
        )
        var_pj = (term_diag + term_off) / (col_props[j] ** 2)
        se_p[j] = np.sqrt(max(0.0, float(var_pj)))

    rows = []
    for idx, cid in enumerate(classes):
        rows.append(
            {
                "class_id": int(cid),
                "class_name": CLASS_NAMES.get(int(cid), str(cid)),
                "mapped_area_km2": float(map_area_km2[cid]),
                "map_weight": float(weights[idx]),
                "sampled_points_mapped": int(row_totals[idx]),
                "unbiased_area_km2": float(unbiased_area_km2[idx]),
                "area_se_km2": float(area_se_km2[idx]),
                "area_ci95_km2": float(area_ci95_km2[idx]),
                "adj_users_acc": float(u_acc[idx]),
                "adj_users_ci95": float(1.96 * se_u[idx]),
                "adj_producers_acc": float(p_acc[idx]),
                "adj_producers_ci95": float(1.96 * se_p[idx]),
            }
        )

    return {
        "overall_adj_oa": oa,
        "overall_adj_oa_ci95": 1.96 * se_oa,
        "area_proportion_matrix": pd.DataFrame(
            p_mat,
            index=[f"Map: {CLASS_NAMES[c]}" for c in classes],
            columns=[f"Ref: {CLASS_NAMES[c]}" for c in classes],
        ),
        "class_table": pd.DataFrame(rows),
    }


def run_independent_mcnemar_and_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    label_a: str,
    label_b: str,
    subset_name: str = "Overall",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact McNemar test and stratified 1,000-iter bootstrap 95% CIs on independent test points."""
    mc = run_mcnemar_comparison(
        y_true=y_true,
        y_pred_a=pred_a,
        y_pred_b=pred_b,
        label_a=label_a,
        label_b=label_b,
        subset_name=subset_name,
    )

    rng = np.random.default_rng(seed)
    classes = np.sort(np.unique(y_true))
    class_indices = [np.flatnonzero(y_true == c) for c in classes]

    oa_deltas = np.empty(n_boot, dtype=np.float64)
    f1_deltas = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        boot_idx = np.concatenate(
            [rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices]
        )
        yt = y_true[boot_idx]
        pa = pred_a[boot_idx]
        pb = pred_b[boot_idx]
        oa_deltas[b] = accuracy_score(yt, pb) - accuracy_score(yt, pa)
        f1_deltas[b] = f1_score(yt, pb, average="macro", zero_division=0) - f1_score(
            yt, pa, average="macro", zero_division=0
        )

    f1_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    f1_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    oa_lo, oa_hi = np.percentile(oa_deltas, [2.5, 97.5])
    f1_lo, f1_hi = np.percentile(f1_deltas, [2.5, 97.5])

    return {
        **mc,
        "macro_f1_a": f1_a,
        "macro_f1_b": f1_b,
        "macro_f1_gain": f1_b - f1_a,
        "oa_gain_ci95_low": float(oa_lo),
        "oa_gain_ci95_high": float(oa_hi),
        "f1_gain_ci95_low": float(f1_lo),
        "f1_gain_ci95_high": float(f1_hi),
    }


def compute_stratum_weighted_oa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    strata: np.ndarray,
    stratum_weights: dict[int, float],
) -> tuple[float, float]:
    """Compute Olofsson stratum-weighted Overall Accuracy and its 95% confidence interval."""
    oa_weighted = 0.0
    var_weighted = 0.0
    for h, w_h in stratum_weights.items():
        mask = strata == h
        n_h = int(mask.sum())
        if n_h == 0:
            continue
        acc_h = float((y_pred[mask] == y_true[mask]).mean())
        oa_weighted += float(w_h) * acc_h
        var_weighted += (float(w_h) ** 2) * acc_h * (1.0 - acc_h) / max(n_h - 1, 1)
    return float(oa_weighted), float(1.96 * np.sqrt(max(0.0, var_weighted)))


def evaluate_human_verified_spatial_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    strata: np.ndarray,
    stratum_weights: dict[int, float],
    feature_names: Sequence[str],
    rf_params: dict[str, Any],
) -> dict[str, Any]:
    """Run 5-fold GroupKFold spatial CV strictly on the 300 human-verified points."""
    oof_pred = np.empty_like(y)
    gkf = GroupKFold(n_splits=5)
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        clf = RandomForestClassifier(**rf_params)
        clf.fit(X[train_idx], y[train_idx])
        oof_pred[val_idx] = clf.predict(X[val_idx])

    oa = float(accuracy_score(y, oof_pred))
    kappa = float(cohen_kappa_score(y, oof_pred))
    macro_f1 = float(f1_score(y, oof_pred, average="macro", zero_division=0))
    macro_iou = float(jaccard_score(y, oof_pred, average="macro", zero_division=0))
    sw_oa, sw_ci95 = compute_stratum_weighted_oa(y, oof_pred, strata, stratum_weights)

    return {
        "n_features": len(feature_names),
        "n_points": int(len(y)),
        "oof_oa": oa,
        "stratum_weighted_oof_oa": sw_oa,
        "stratum_weighted_oof_ci95": sw_ci95,
        "kappa": kappa,
        "macro_f1": macro_f1,
        "macro_iou": macro_iou,
        "oof_pred": oof_pred,
    }


