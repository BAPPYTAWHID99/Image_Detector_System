import os
import tempfile
from pathlib import Path

from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from .utils.classifier import classify_feature_vector, heuristic_notice
from .utils.feature_extractor import (
    FEATURE_NAMES,
    extract_features_from_path,
    image_file_to_data_uri,
    feature_vector_from_path,
    plot_frequency_spectrum_base64,
)
from .utils.statistics_loader import load_or_build_reference_stats


def _feature_label(name):
    return name.replace("_", " ").title()


def _build_feature_rows(features, stats):
    rows = []
    class_stats = stats.get("class_stats", {})
    real_stats = class_stats.get("REAL", {})
    ai_stats = class_stats.get("AI", {})

    for feature_name in FEATURE_NAMES:
        value = float(features[feature_name])
        real_mean = float(real_stats.get("raw_mean", {}).get(feature_name, 0.0))
        real_std = float(real_stats.get("raw_std", {}).get(feature_name, 0.0))
        ai_mean = float(ai_stats.get("raw_mean", {}).get(feature_name, 0.0))
        ai_std = float(ai_stats.get("raw_std", {}).get(feature_name, 0.0))

        lower = min(real_mean - real_std, ai_mean - ai_std, value)
        upper = max(real_mean + real_std, ai_mean + ai_std, value)
        span = upper - lower if upper > lower else 1.0
        marker_position = max(0.0, min(100.0, ((value - lower) / span) * 100.0))

        rows.append(
            {
                "name": feature_name,
                "label": _feature_label(feature_name),
                "value": round(value, 4),
                "real_mean": round(real_mean, 4),
                "real_std": round(real_std, 4),
                "ai_mean": round(ai_mean, 4),
                "ai_std": round(ai_std, 4),
                "marker_position": round(marker_position, 2),
                "real_lower": round(real_mean - real_std, 4),
                "real_upper": round(real_mean + real_std, 4),
                "ai_lower": round(ai_mean - ai_std, 4),
                "ai_upper": round(ai_mean + ai_std, 4),
            }
        )

    return rows


def _build_explanation(features, stats, prediction, confidence):
    class_stats = stats.get("class_stats", {})
    real_stats = class_stats.get("REAL", {})
    ai_stats = class_stats.get("AI", {})

    scored_features = []
    for feature_name in FEATURE_NAMES:
        value = float(features[feature_name])
        real_mean = float(real_stats.get("raw_mean", {}).get(feature_name, value))
        real_std = max(float(real_stats.get("raw_std", {}).get(feature_name, 1.0)), 1e-6)
        ai_mean = float(ai_stats.get("raw_mean", {}).get(feature_name, value))
        ai_std = max(float(ai_stats.get("raw_std", {}).get(feature_name, 1.0)), 1e-6)

        real_score = abs(value - real_mean) / real_std
        ai_score = abs(value - ai_mean) / ai_std
        if prediction == "REAL":
            margin = ai_score - real_score
        else:
            margin = real_score - ai_score
        scored_features.append((margin, feature_name, value, real_mean, real_std, ai_mean, ai_std))

    scored_features.sort(reverse=True)
    top_features = scored_features[:3]

    clauses = []
    for margin, feature_name, value, real_mean, real_std, ai_mean, ai_std in top_features:
        readable = _feature_label(feature_name)
        if prediction == "REAL":
            clauses.append(
                f"{readable} ({value:.3f}) is closer to the REAL profile {real_mean:.3f}±{real_std:.3f} than the AI profile {ai_mean:.3f}±{ai_std:.3f}"
            )
        else:
            clauses.append(
                f"{readable} ({value:.3f}) is closer to the AI profile {ai_mean:.3f}±{ai_std:.3f} than the REAL profile {real_mean:.3f}±{real_std:.3f}"
            )

    explanation = f"The classifier predicts {prediction} with {confidence * 100:.1f}% confidence. "
    if clauses:
        explanation += " ".join(clauses[:2]) + "."
        if len(clauses) > 2:
            explanation += f" Additional evidence comes from {clauses[2].split(' is closer ')[0].lower()}."
    else:
        explanation += "The measured feature vector matched the learned profile more closely overall."
    return explanation


def _clean_temp_file(path):
    try:
        os.remove(path)
    except OSError:
        pass


@require_http_methods(["GET", "POST"])
def upload_image(request):
    if request.method == "GET":
        return render(request, "classifier/upload.html")

    uploaded_file = request.FILES.get("image")
    if uploaded_file is None:
        return render(request, "classifier/upload.html", {"error": "Please choose an image file to analyze."})

    suffix = Path(uploaded_file.name).suffix.lower() or ".tmp"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            for chunk in uploaded_file.chunks():
                temp_file.write(chunk)
            temp_path = temp_file.name

        stats = load_or_build_reference_stats()

        features = extract_features_from_path(temp_path)
        feature_vector = feature_vector_from_path(temp_path)
        classification = classify_feature_vector(feature_vector, stats)

        original_image_data = image_file_to_data_uri(temp_path)
        spectrum_data = plot_frequency_spectrum_base64(temp_path)

        feature_rows = _build_feature_rows(features, stats)
        explanation = _build_explanation(
            features,
            stats,
            classification["predicted_class"],
            classification["confidence"],
        )

        context = {
            "predicted_class": classification["predicted_class"],
            "confidence_percent": round(classification["confidence"] * 100.0, 2),
            "feature_rows": feature_rows,
            "explanation": explanation,
            "original_image_data": original_image_data,
            "spectrum_data": spectrum_data,
            "stats_warning": stats.get("warning", ""),
            "classification_method": classification.get("method", "gaussian_nb"),
            "heuristic_notice": heuristic_notice(stats),
        }

        return render(request, "classifier/result.html", context)
    except ValueError as exc:
        return render(
            request,
            "classifier/upload.html",
            {"error": f"The uploaded file is not a valid image or could not be processed: {exc}"},
        )
    except Exception:
        return render(
            request,
            "classifier/upload.html",
            {"error": "Feature extraction failed. Please try another image or re-upload a clean file."},
        )
    finally:
        if temp_path:
            _clean_temp_file(temp_path)
