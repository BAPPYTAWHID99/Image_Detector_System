from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "edge_density",
    "sharpness",
    "high_frequency_energy_ratio",
    "noise_estimate",
    "histogram_skewness",
    "histogram_kurtosis",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "entropy",
    "coefficient_of_variation",
    "lbp_hist_variance",
]


def is_image_file(file_name: str) -> bool:
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return Path(file_name).suffix.lower() in valid_ext


def load_grayscale_image(image_path: str | Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return image


def compute_mean_intensity(image: np.ndarray) -> float:
    return float(np.mean(image))


def compute_std_intensity(image: np.ndarray) -> float:
    return float(np.std(image))


def compute_edge_density(image: np.ndarray) -> float:
    edges = cv2.Canny(image, 100, 200)
    return float(np.mean(edges > 0))


def compute_sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def compute_high_frequency_energy_ratio(image: np.ndarray) -> float:
    spectrum = np.fft.fft2(image.astype(np.float64))
    shifted = np.fft.fftshift(spectrum)
    energy = np.abs(shifted) ** 2

    rows, cols = image.shape
    row_freq = np.fft.fftfreq(rows)
    col_freq = np.fft.fftfreq(cols)
    grid_y, grid_x = np.meshgrid(np.fft.fftshift(row_freq), np.fft.fftshift(col_freq), indexing="ij")
    radius = np.sqrt(grid_x**2 + grid_y**2)

    nyquist_radius = 0.5
    high_frequency_mask = radius >= (0.75 * nyquist_radius)
    total_energy = float(np.sum(energy))
    if total_energy <= 0.0:
        return 0.0
    return float(np.sum(energy[high_frequency_mask]) / total_energy)


def compute_noise_estimate(image: np.ndarray) -> float:
    median_filtered = cv2.medianBlur(image, 3)
    difference = image.astype(np.float64) - median_filtered.astype(np.float64)
    return float(np.std(difference))


def _histogram_probabilities(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    histogram, bin_edges = np.histogram(image.ravel(), bins=256, range=(0, 256), density=False)
    total = float(histogram.sum())
    if total <= 0.0:
        return np.zeros_like(histogram, dtype=np.float64), bin_edges[:-1].astype(np.float64)
    probabilities = histogram.astype(np.float64) / total
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return probabilities, centers


def compute_histogram_skewness(image: np.ndarray) -> float:
    probabilities, centers = _histogram_probabilities(image)
    mean_value = float(np.sum(probabilities * centers))
    centered = centers - mean_value
    second_moment = float(np.sum(probabilities * centered**2))
    if second_moment <= 0.0:
        return 0.0
    third_moment = float(np.sum(probabilities * centered**3))
    return float(third_moment / (second_moment ** 1.5))


def compute_histogram_kurtosis(image: np.ndarray) -> float:
    probabilities, centers = _histogram_probabilities(image)
    mean_value = float(np.sum(probabilities * centers))
    centered = centers - mean_value
    second_moment = float(np.sum(probabilities * centered**2))
    if second_moment <= 0.0:
        return 0.0
    fourth_moment = float(np.sum(probabilities * centered**4))
    return float(fourth_moment / (second_moment**2))


def compute_entropy(image: np.ndarray) -> float:
    probabilities, _ = _histogram_probabilities(image)
    non_zero = probabilities > 0.0
    if not np.any(non_zero):
        return 0.0
    return float(-np.sum(probabilities[non_zero] * np.log2(probabilities[non_zero])))


def compute_coefficient_of_variation(image: np.ndarray) -> float:
    mean_value = compute_mean_intensity(image)
    std_value = compute_std_intensity(image)
    if abs(mean_value) <= 1e-9:
        return 0.0
    return float(std_value / mean_value)


def compute_glcm_features(image: np.ndarray) -> tuple[float, float, float]:
    quantized_image = np.floor(image.astype(np.float64) / 32.0).astype(np.uint8)
    quantized_image = np.clip(quantized_image, 0, 7)

    glcm = graycomatrix(
        quantized_image,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, np.pi * 3 / 4],
        levels=8,
        symmetric=True,
        normed=True,
    )
    contrast = float(graycoprops(glcm, "contrast").mean())
    homogeneity = float(graycoprops(glcm, "homogeneity").mean())
    energy = float(graycoprops(glcm, "energy").mean())
    return contrast, homogeneity, energy


def compute_lbp_histogram_variance(image: np.ndarray) -> float:
    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    histogram, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 8 + 3 + 1), range=(0, 11), density=True)
    return float(np.var(histogram.astype(np.float64)))


def extract_features_from_path(image_path: str | Path) -> dict[str, float]:
    image = load_grayscale_image(image_path)
    glcm_contrast, glcm_homogeneity, glcm_energy = compute_glcm_features(image)
    return {
        "mean_intensity": compute_mean_intensity(image),
        "std_intensity": compute_std_intensity(image),
        "edge_density": compute_edge_density(image),
        "sharpness": compute_sharpness(image),
        "high_frequency_energy_ratio": compute_high_frequency_energy_ratio(image),
        "noise_estimate": compute_noise_estimate(image),
        "histogram_skewness": compute_histogram_skewness(image),
        "histogram_kurtosis": compute_histogram_kurtosis(image),
        "glcm_contrast": glcm_contrast,
        "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy,
        "entropy": compute_entropy(image),
        "coefficient_of_variation": compute_coefficient_of_variation(image),
        "lbp_hist_variance": compute_lbp_histogram_variance(image),
    }


def feature_vector_from_path(image_path: str | Path) -> np.ndarray:
    features = extract_features_from_path(image_path)
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)


def image_file_to_data_uri(image_path: str | Path) -> str:
    encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    suffix = Path(image_path).suffix.lower().lstrip(".") or "png"
    return f"data:image/{suffix};base64,{encoded}"


def plot_frequency_spectrum_base64(image_path: str | Path) -> str:
    image = load_grayscale_image(image_path)
    f_transform = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

    figure = plt.figure(figsize=(10, 4))
    left_axis = figure.add_subplot(1, 2, 1)
    left_axis.imshow(image, cmap="gray")
    left_axis.set_title("Original Image")
    left_axis.set_xticks([])
    left_axis.set_yticks([])

    right_axis = figure.add_subplot(1, 2, 2)
    right_axis.imshow(magnitude_spectrum, cmap="gray")
    right_axis.set_title("Frequency Spectrum")
    right_axis.set_xticks([])
    right_axis.set_yticks([])

    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=220, bbox_inches="tight")
    plt.close(figure)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def extract_all_features(image_path: str | Path):
    features = extract_features_from_path(image_path)
    feature_vector = np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)
    return features, feature_vector
