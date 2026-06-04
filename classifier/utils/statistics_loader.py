from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .feature_extractor import FEATURE_NAMES, extract_features_from_path, is_image_file


RANDOM_SEED = 42
MAX_IMAGES_PER_CLASS = 2000
FEATURE_SELECTION_SIZE = 10
STATS_SCHEMA_VERSION = 2
REFERENCE_STATS_PATH = Path(__file__).resolve().with_name("reference_stats.json")
DATASET_ROOT = Path(__file__).resolve().parents[2] / "archive" / "Data"

FALLBACK_SELECTED_FEATURES = FEATURE_NAMES[: min(FEATURE_SELECTION_SIZE, len(FEATURE_NAMES))]
FALLBACK_CLASS_PROFILES = {
    "REAL": {
        "mean_intensity": 136.0,
        "std_intensity": 52.0,
        "edge_density": 0.16,
        "sharpness": 1280.0,
        "high_frequency_energy_ratio": 0.18,
        "noise_estimate": 7.0,
        "histogram_skewness": 0.42,
        "histogram_kurtosis": 3.4,
        "glcm_contrast": 260.0,
        "glcm_homogeneity": 0.66,
        "glcm_energy": 0.39,
        "entropy": 5.2,
        "coefficient_of_variation": 0.38,
        "lbp_hist_variance": 0.0042,
    },
    "AI": {
        "mean_intensity": 127.0,
        "std_intensity": 41.0,
        "edge_density": 0.29,
        "sharpness": 430.0,
        "high_frequency_energy_ratio": 0.31,
        "noise_estimate": 4.8,
        "histogram_skewness": 0.12,
        "histogram_kurtosis": 2.6,
        "glcm_contrast": 430.0,
        "glcm_homogeneity": 0.48,
        "glcm_energy": 0.30,
        "entropy": 4.5,
        "coefficient_of_variation": 0.31,
        "lbp_hist_variance": 0.0074,
    },
}


def _class_profile_to_maps(class_name: str, std_scale: float = 1.0):
    profile = FALLBACK_CLASS_PROFILES[class_name]
    raw_mean = {feature_name: float(profile[feature_name]) for feature_name in FEATURE_NAMES}
    raw_std = {}
    for feature_name in FEATURE_NAMES:
        base_value = abs(float(profile[feature_name]))
        if feature_name in {"edge_density", "glcm_homogeneity", "glcm_energy", "coefficient_of_variation", "lbp_hist_variance"}:
            raw_std[feature_name] = float(max(base_value * 0.25, 0.01) * std_scale)
        elif feature_name in {"histogram_skewness", "histogram_kurtosis"}:
            raw_std[feature_name] = float(max(base_value * 0.20, 0.05) * std_scale)
        elif feature_name in {"entropy"}:
            raw_std[feature_name] = float(max(base_value * 0.12, 0.15) * std_scale)
        elif feature_name in {"mean_intensity", "std_intensity"}:
            raw_std[feature_name] = float(max(base_value * 0.18, 2.5) * std_scale)
        else:
            raw_std[feature_name] = float(max(base_value * 0.22, 1.0) * std_scale)
    return raw_mean, raw_std


FALLBACK_CLASS_STATS = {}
for _class_name in ("REAL", "AI"):
    _raw_mean, _raw_std = _class_profile_to_maps(_class_name)
    FALLBACK_CLASS_STATS[_class_name] = {
        "sample_count": 0,
        "raw_mean": _raw_mean,
        "raw_std": _raw_std,
        "raw_variance": [float(_raw_std[name] ** 2) for name in FEATURE_NAMES],
        "raw_covariance": np.eye(len(FEATURE_NAMES)).tolist(),
        "selected_scaled_mean": [0.0] * len(FALLBACK_SELECTED_FEATURES),
        "selected_scaled_variance": [1.0] * len(FALLBACK_SELECTED_FEATURES),
        "selected_scaled_covariance": np.eye(len(FALLBACK_SELECTED_FEATURES)).tolist(),
    }


def _is_dataset_available(dataset_root: Path) -> bool:
    return dataset_root.exists() and any((dataset_root / class_name).is_dir() for class_name in ("REAL", "AI"))


def _sample_paths(paths, max_count, rng):
    if len(paths) <= max_count:
        return paths
    indices = rng.choice(len(paths), size=max_count, replace=False)
    return [paths[index] for index in np.sort(indices)]


def _collect_dataset_rows(dataset_root: Path):
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    class_sizes = {}

    for class_name in ("REAL", "AI"):
        class_dir = dataset_root / class_name
        if not class_dir.exists():
            continue

        image_paths = sorted([path for path in class_dir.iterdir() if path.is_file() and is_image_file(path.name)])
        class_sizes[class_name] = len(image_paths)
        for image_path in _sample_paths(image_paths, MAX_IMAGES_PER_CLASS, rng):
            try:
                feature_row = extract_features_from_path(image_path)
            except Exception:
                continue
            feature_row["class"] = class_name
            rows.append(feature_row)

    return rows, class_sizes


def _build_fallback_stats(dataset_root: Path):
    return {
        "schema_version": STATS_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "generated_from_dataset": False,
        "warning": "Dataset folder was not available, so the app is using heuristic fallback statistics.",
        "feature_names": FEATURE_NAMES,
        "selected_feature_names": FALLBACK_SELECTED_FEATURES,
        "feature_selection_method": "fallback",
        "feature_selection_scores": {feature_name: 0.0 for feature_name in FEATURE_NAMES},
        "class_order": ["REAL", "AI"],
        "class_priors": {"REAL": 0.5, "AI": 0.5},
        "scaler": {"mean": [0.0] * len(FALLBACK_SELECTED_FEATURES), "scale": [1.0] * len(FALLBACK_SELECTED_FEATURES)},
        "class_stats": FALLBACK_CLASS_STATS,
        "logistic_model": None,
        "fallback_rules": {"edge_density_threshold_for_ai": 0.4, "sharpness_threshold_for_ai": 150.0},
    }


def _fit_scaler(feature_matrix: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(feature_matrix)
    return scaler


def _create_scaler_from_params(mean, scale):
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(mean, dtype=np.float64)
    scaler.scale_ = np.asarray(scale, dtype=np.float64)
    scaler.var_ = np.square(scaler.scale_)
    scaler.n_features_in_ = len(scaler.mean_)
    scaler.n_samples_seen_ = 1
    return scaler


def _select_feature_names(raw_matrix: np.ndarray, labels: np.ndarray):
    selected_count = min(FEATURE_SELECTION_SIZE, len(FEATURE_NAMES))
    feature_scores = None
    selection_method = "mutual_info_classif"

    try:
        if len(np.unique(labels)) > 1:
            feature_scores = mutual_info_classif(raw_matrix, labels, random_state=RANDOM_SEED)
        else:
            feature_scores = np.var(raw_matrix, axis=0)
            selection_method = "variance"
    except Exception:
        feature_scores = np.var(raw_matrix, axis=0)
        selection_method = "variance"

    ranked_indices = np.argsort(feature_scores)[::-1][:selected_count]
    selected_feature_names = [FEATURE_NAMES[index] for index in ranked_indices]
    score_map = {FEATURE_NAMES[index]: float(feature_scores[index]) for index in range(len(FEATURE_NAMES))}
    return selected_feature_names, score_map, selection_method


def _train_logistic_model(selected_scaled_matrix: np.ndarray, labels: np.ndarray):
    if len(np.unique(labels)) < 2:
        return None

    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
    try:
        model.fit(selected_scaled_matrix, labels)
    except Exception:
        return None

    return {
        "classes": [str(class_name) for class_name in model.classes_.tolist()],
        "coef": [[float(value) for value in row] for row in model.coef_.tolist()],
        "intercept": [float(value) for value in model.intercept_.tolist()],
    }


def _summarize_class(raw_matrix, selected_scaled_matrix, labels, class_name, selected_indices):
    class_mask = labels == class_name
    class_raw = raw_matrix[class_mask]
    class_selected_scaled = selected_scaled_matrix[class_mask]

    raw_mean = np.mean(class_raw, axis=0)
    raw_variance = np.var(class_raw, axis=0)
    raw_covariance = np.cov(class_raw, rowvar=False) if len(class_raw) > 1 else np.eye(class_raw.shape[1])
    selected_scaled_mean = np.mean(class_selected_scaled, axis=0)
    selected_scaled_variance = np.var(class_selected_scaled, axis=0)
    selected_scaled_covariance = np.cov(class_selected_scaled, rowvar=False) if len(class_selected_scaled) > 1 else np.eye(class_selected_scaled.shape[1])

    raw_mean_map = {feature_name: float(raw_mean[index]) for index, feature_name in enumerate(FEATURE_NAMES)}
    raw_std_map = {feature_name: float(np.sqrt(max(raw_variance[index], 0.0))) for index, feature_name in enumerate(FEATURE_NAMES)}

    return {
        "sample_count": int(class_mask.sum()),
        "raw_mean": raw_mean_map,
        "raw_std": raw_std_map,
        "raw_variance": [float(value) for value in raw_variance.tolist()],
        "raw_covariance": raw_covariance.tolist(),
        "selected_scaled_mean": [float(value) for value in selected_scaled_mean.tolist()],
        "selected_scaled_variance": [float(value) for value in selected_scaled_variance.tolist()],
        "selected_scaled_covariance": selected_scaled_covariance.tolist(),
    }


def _build_dataset_stats(dataset_root: Path):
    rows, class_sizes = _collect_dataset_rows(dataset_root)
    if not rows:
        return _build_fallback_stats(dataset_root)

    raw_matrix = np.array([[row[name] for name in FEATURE_NAMES] for row in rows], dtype=np.float64)
    labels = np.array([row["class"] for row in rows], dtype=object)

    selected_feature_names, feature_selection_scores, selection_method = _select_feature_names(raw_matrix, labels)
    selected_indices = [FEATURE_NAMES.index(feature_name) for feature_name in selected_feature_names]
    selected_raw_matrix = raw_matrix[:, selected_indices]

    scaler = _fit_scaler(selected_raw_matrix)
    selected_scaled_matrix = scaler.transform(selected_raw_matrix)

    class_stats = {
        class_name: _summarize_class(raw_matrix, selected_scaled_matrix, labels, class_name, selected_indices)
        for class_name in ("REAL", "AI")
        if class_name in class_sizes
    }

    if not class_stats:
        return _build_fallback_stats(dataset_root)

    total_count = sum(class_sizes.get(class_name, 0) for class_name in class_stats)
    priors = {
        class_name: (class_sizes.get(class_name, 0) / total_count if total_count else 0.5)
        for class_name in class_stats
    }

    logistic_model = _train_logistic_model(selected_scaled_matrix, labels)

    return {
        "schema_version": STATS_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "generated_from_dataset": True,
        "feature_names": FEATURE_NAMES,
        "selected_feature_names": selected_feature_names,
        "feature_selection_method": selection_method,
        "feature_selection_scores": feature_selection_scores,
        "class_order": list(class_stats.keys()),
        "class_sizes": class_sizes,
        "class_priors": priors,
        "scaler": {
            "mean": [float(value) for value in scaler.mean_.tolist()],
            "scale": [float(value) for value in scaler.scale_.tolist()],
        },
        "class_stats": class_stats,
        "logistic_model": logistic_model,
        "fallback_rules": {"edge_density_threshold_for_ai": 0.4, "sharpness_threshold_for_ai": 150.0},
    }


def _load_stats_file(stats_path: Path):
    if not stats_path.exists():
        return None
    try:
        return json.loads(stats_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_stats_file(stats_path: Path, stats: dict):
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")


def _stats_need_refresh(existing_stats: dict | None):
    if not existing_stats:
        return True
    if existing_stats.get("schema_version") != STATS_SCHEMA_VERSION:
        return True
    if existing_stats.get("feature_names") != FEATURE_NAMES:
        return True
    if existing_stats.get("generated_from_dataset"):
        selected_feature_names = existing_stats.get("selected_feature_names") or []
        if not selected_feature_names:
            return True
        if existing_stats.get("logistic_model") is None:
            return True
    return False


def _attach_scaler_object(stats: dict):
    stats["scaler_object"] = _create_scaler_from_params(
        stats.get("scaler", {}).get("mean", [0.0] * len(stats.get("selected_feature_names", []))),
        stats.get("scaler", {}).get("scale", [1.0] * len(stats.get("selected_feature_names", []))),
    )
    return stats


def load_or_build_reference_stats(force_rebuild: bool = False, dataset_root: Path | None = None):
    dataset_root = dataset_root or DATASET_ROOT
    existing_stats = None if force_rebuild else _load_stats_file(REFERENCE_STATS_PATH)

    if not _stats_need_refresh(existing_stats):
        return _attach_scaler_object(existing_stats)

    dataset_available = _is_dataset_available(dataset_root)
    if dataset_available:
        rebuilt_stats = _build_dataset_stats(dataset_root)
    else:
        rebuilt_stats = _build_fallback_stats(dataset_root)

    _write_stats_file(REFERENCE_STATS_PATH, rebuilt_stats)
    return _attach_scaler_object(rebuilt_stats)


def get_stats_loader():
    stats = load_or_build_reference_stats()
    scaler = stats.get("scaler_object")
    if not stats.get("generated_from_dataset"):
        return None, None
    return stats, scaler
