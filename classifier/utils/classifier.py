from __future__ import annotations

import math

import numpy as np

from .feature_extractor import FEATURE_NAMES, feature_vector_from_path
from .statistics_loader import get_stats_loader


EDGE_DENSITY_INDEX = FEATURE_NAMES.index("edge_density")
SHARPNESS_INDEX = FEATURE_NAMES.index("sharpness")
LOW_CONFIDENCE_THRESHOLD = 0.72


def _softmax(log_probabilities):
    values = np.asarray(log_probabilities, dtype=np.float64)
    values = values - np.max(values)
    probabilities = np.exp(values)
    return probabilities / np.sum(probabilities)


def _coerce_feature_vector(feature_vector):
    if isinstance(feature_vector, dict):
        return np.asarray([feature_vector[name] for name in FEATURE_NAMES], dtype=np.float64)

    array = np.asarray(feature_vector, dtype=np.float64)
    if array.ndim == 2 and array.shape[0] == 1:
        array = array[0]
    return array.reshape(-1)


def _selected_feature_vector(feature_vector, stats):
    numeric_vector = _coerce_feature_vector(feature_vector)
    selected_feature_names = stats.get("selected_feature_names") or FEATURE_NAMES

    if numeric_vector.size == len(selected_feature_names) and len(selected_feature_names) != len(FEATURE_NAMES):
        return numeric_vector, selected_feature_names

    selected_indices = [FEATURE_NAMES.index(feature_name) for feature_name in selected_feature_names]
    return numeric_vector[selected_indices], selected_feature_names


def _gaussian_log_probability(value, mean, variance):
    safe_variance = max(float(variance), 1e-9)
    return -0.5 * (math.log(2.0 * math.pi * safe_variance) + ((float(value) - float(mean)) ** 2) / safe_variance)


def _mahalanobis_distance(feature_vector, mean_vector, covariance_matrix):
    covariance = np.asarray(covariance_matrix, dtype=np.float64)
    covariance = covariance + np.eye(covariance.shape[0]) * 1e-9
    inverse_covariance = np.linalg.pinv(covariance)
    delta = np.asarray(feature_vector, dtype=np.float64) - np.asarray(mean_vector, dtype=np.float64)
    return float(np.sqrt(np.maximum(delta.T @ inverse_covariance @ delta, 0.0)))


def _scale_selected_features(feature_vector, stats):
    scaler = stats.get("scaler_object")
    if scaler is None:
        scaler = stats.get("scaler")

    selected_vector, _ = _selected_feature_vector(feature_vector, stats)
    if hasattr(scaler, "transform"):
        return scaler.transform(selected_vector.reshape(1, -1))[0]
    return np.asarray(selected_vector, dtype=np.float64)


def _classify_with_gaussian_nb(feature_vector, stats):
    scaled_vector = _scale_selected_features(feature_vector, stats)

    class_stats = stats.get("class_stats", {})
    class_priors = stats.get("class_priors", {})
    class_order = stats.get("class_order") or sorted(class_stats.keys())

    log_probabilities = {}
    for class_name in class_order:
        current_stats = class_stats[class_name]
        prior = float(class_priors.get(class_name, 0.5))
        log_probability = math.log(max(prior, 1e-9))

        if "selected_scaled_mean" in current_stats and "selected_scaled_variance" in current_stats:
            means = current_stats["selected_scaled_mean"]
            variances = current_stats["selected_scaled_variance"]
        else:
            means = [0.0] * len(scaled_vector)
            variances = [1.0] * len(scaled_vector)

        for index, value in enumerate(scaled_vector):
            log_probability += _gaussian_log_probability(value, means[index], variances[index])

        log_probabilities[class_name] = log_probability

    ranked_classes = sorted(log_probabilities.items(), key=lambda item: item[1], reverse=True)
    probabilities = _softmax([log_probabilities[class_name] for class_name in class_order])
    probability_map = {class_name: float(probabilities[index]) for index, class_name in enumerate(class_order)}

    mahalanobis_scores = {}
    for class_name in class_order:
        current_stats = class_stats[class_name]
        if "scaled_covariance" in current_stats and "scaled_mean" in current_stats:
            mahalanobis_scores[class_name] = _mahalanobis_distance(
                scaled_vector,
                current_stats["scaled_mean"],
                current_stats["scaled_covariance"],
            )

    if len(ranked_classes) > 1:
        score_gap = abs(ranked_classes[0][1] - ranked_classes[1][1])
        if score_gap < 0.05 and mahalanobis_scores:
            ranked_by_distance = sorted(mahalanobis_scores.items(), key=lambda item: item[1])
            if ranked_by_distance and ranked_by_distance[0][0] != ranked_classes[0][0]:
                predicted_class = ranked_by_distance[0][0]
            else:
                predicted_class = ranked_classes[0][0]
        else:
            predicted_class = ranked_classes[0][0]
    else:
        predicted_class = ranked_classes[0][0]

    return {
        "predicted_class": predicted_class,
        "confidence": float(probability_map[predicted_class]),
        "log_probabilities": {class_name: float(value) for class_name, value in log_probabilities.items()},
        "probabilities": probability_map,
        "mahalanobis_scores": mahalanobis_scores,
        "method": "gaussian_nb",
    }


def _softmax_from_logits(logits):
    values = np.asarray(logits, dtype=np.float64)
    values = values - np.max(values)
    probabilities = np.exp(values)
    return probabilities / np.sum(probabilities)


def _classify_with_logistic_regression(feature_vector, stats):
    logistic_model = stats.get("logistic_model") or {}
    classes = logistic_model.get("classes") or []
    coefficients = logistic_model.get("coef")
    intercept = logistic_model.get("intercept")
    if not classes or coefficients is None or intercept is None:
        return None

    scaled_vector = _scale_selected_features(feature_vector, stats)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    intercept = np.asarray(intercept, dtype=np.float64)

    if coefficients.ndim == 1:
        coefficients = coefficients.reshape(1, -1)

    if len(classes) == 2 and coefficients.shape[0] == 1:
        logit = float(np.dot(scaled_vector, coefficients[0]) + intercept[0])
        positive_probability = float(1.0 / (1.0 + np.exp(-logit)))
        negative_probability = 1.0 - positive_probability
        probability_map = {
            classes[0]: negative_probability,
            classes[1]: positive_probability,
        }
        predicted_class = classes[1] if positive_probability >= 0.5 else classes[0]
        return {
            "predicted_class": predicted_class,
            "confidence": float(probability_map[predicted_class]),
            "log_probabilities": {},
            "probabilities": probability_map,
            "mahalanobis_scores": {},
            "method": "logistic_regression",
        }

    logits = np.dot(coefficients, scaled_vector) + intercept
    probabilities = _softmax_from_logits(logits)
    probability_map = {classes[index]: float(probabilities[index]) for index in range(len(classes))}
    predicted_class = max(probability_map.items(), key=lambda item: item[1])[0]
    return {
        "predicted_class": predicted_class,
        "confidence": float(probability_map[predicted_class]),
        "log_probabilities": {},
        "probabilities": probability_map,
        "mahalanobis_scores": {},
        "method": "logistic_regression",
    }


def _heuristic_classification(feature_vector, stats):
    edge_density_threshold = float(stats.get("fallback_rules", {}).get("edge_density_threshold_for_ai", 0.4))
    sharpness_threshold = float(stats.get("fallback_rules", {}).get("sharpness_threshold_for_ai", 150.0))

    edge_density = float(feature_vector[EDGE_DENSITY_INDEX])
    sharpness = float(feature_vector[SHARPNESS_INDEX])

    if edge_density > edge_density_threshold or sharpness < sharpness_threshold:
        predicted_class = "AI"
    else:
        predicted_class = "REAL"

    margin = abs(edge_density - edge_density_threshold) + abs(sharpness - sharpness_threshold) / max(sharpness_threshold, 1.0)
    confidence = float(np.clip(0.5 + min(margin / 4.0, 0.45), 0.5, 0.95))

    probability_map = {
        predicted_class: confidence,
        ("REAL" if predicted_class == "AI" else "AI"): 1.0 - confidence,
    }

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "log_probabilities": {},
        "probabilities": probability_map,
        "method": "heuristic",
    }


def classify_feature_vector(feature_vector, stats):
    feature_vector = _coerce_feature_vector(feature_vector)
    if not stats or not stats.get("generated_from_dataset"):
        return _heuristic_classification(feature_vector, stats or {})

    gaussian_result = _classify_with_gaussian_nb(feature_vector, stats)
    logistic_result = _classify_with_logistic_regression(feature_vector, stats)
    if logistic_result and (
        gaussian_result["confidence"] < LOW_CONFIDENCE_THRESHOLD
        or logistic_result["confidence"] >= gaussian_result["confidence"] + 0.08
    ):
        logistic_result["method"] = f"{gaussian_result['method']}+logistic_fallback"
        return logistic_result

    return gaussian_result


def classify_image(image_path, stats):
    feature_vector = feature_vector_from_path(image_path)
    return classify_feature_vector(feature_vector, stats)


def classify_features(feature_vector: np.ndarray):
    stats, scaler = get_stats_loader()
    if stats is None or scaler is None:
        return _heuristic_classification(feature_vector, {})
    return _classify_with_gaussian_nb(feature_vector, stats)


def heuristic_notice(stats):
    if not stats or not stats.get("generated_from_dataset"):
        return "Heuristic fallback is active because dataset statistics were unavailable."
    return ""
