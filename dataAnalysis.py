import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Project and dataset paths (same directory as source code)
PROJECT_DIR = Path(__file__).resolve().parent
BASE_PATH = PROJECT_DIR / "archive" / "Data"

# Output files saved directly in the same project directory
COUNT_CSV_PATH = PROJECT_DIR / "class_counts.csv"
SUMMARY_CSV_PATH = PROJECT_DIR / "class_metrics_summary.csv"
SAMPLE_METRICS_CSV_PATH = PROJECT_DIR / "sampled_image_metrics.csv"
DISTRIBUTION_PNG_PATH = PROJECT_DIR / "class_distribution.png"
SPECTRUM_PNG_PATH = PROJECT_DIR / "frequency_spectrum.png"
INTENSITY_HIST_PNG_PATH = PROJECT_DIR / "intensity_histogram_by_class.png"
EDGE_DENSITY_BOX_PNG_PATH = PROJECT_DIR / "edge_density_boxplot.png"
SHARPNESS_BOX_PNG_PATH = PROJECT_DIR / "sharpness_boxplot.png"
CORRELATION_PNG_PATH = PROJECT_DIR / "metrics_correlation_heatmap.png"

# Sampling controls to keep runtime manageable on large datasets
MAX_IMAGES_PER_CLASS_FOR_METRICS = 1200
MAX_IMAGES_PER_CLASS_FOR_HIST = 500
RANDOM_SEED = 42


def is_image_file(file_name):
   valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
   return Path(file_name).suffix.lower() in valid_ext


def get_class_image_paths(path):
   if not path.exists():
      raise FileNotFoundError(f"Dataset directory not found: {path}")

   class_dirs = sorted([c for c in path.iterdir() if c.is_dir()])
   if not class_dirs:
      raise ValueError(f"No class folders found under: {path}")

   class_to_paths = {}
   for class_dir in class_dirs:
      image_paths = sorted([f for f in class_dir.iterdir() if f.is_file() and is_image_file(f.name)])
      class_to_paths[class_dir.name] = image_paths

   return class_to_paths


def build_count_table(class_to_paths):
   rows = []
   total_images = sum(len(paths) for paths in class_to_paths.values())
   for class_name, paths in class_to_paths.items():
      count = len(paths)
      percentage = (count / total_images * 100.0) if total_images else 0.0
      rows.append({"class": class_name, "image_count": count, "percentage": round(percentage, 2)})
   return pd.DataFrame(rows), total_images


def plot_distribution(df):
   plt.figure(figsize=(8, 5))
   bars = plt.bar(
      df["class"],
      df["image_count"],
      color=plt.cm.magma(np.linspace(0.25, 0.85, len(df))),
   )
   plt.title("Class Distribution: Real vs AI-Generated (CIFAKE)")
   plt.ylabel("Number of Images")
   for idx, bar in enumerate(bars):
      value = int(df.iloc[idx]["image_count"])
      pct = float(df.iloc[idx]["percentage"])
      plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
   plt.tight_layout()
   plt.savefig(DISTRIBUTION_PNG_PATH, dpi=220)
   plt.show()


def find_first_image(class_to_paths):
   for class_name in sorted(class_to_paths):
      paths = class_to_paths[class_name]
      if paths:
         return paths[0]
   return None


def plot_frequency_spectrum(image_path):
   img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
   if img is None:
      raise FileNotFoundError(f"Could not read image: {image_path}")

   f_transform = np.fft.fft2(img)
   f_shift = np.fft.fftshift(f_transform)
   magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)

   plt.figure(figsize=(10, 4))
   plt.subplot(1, 2, 1)
   plt.imshow(img, cmap="gray")
   plt.title("Original Image")
   plt.xticks([])
   plt.yticks([])

   plt.subplot(1, 2, 2)
   plt.imshow(magnitude_spectrum, cmap="gray")
   plt.title("Frequency Spectrum")
   plt.xticks([])
   plt.yticks([])

   plt.tight_layout()
   plt.savefig(SPECTRUM_PNG_PATH, dpi=220)
   plt.show()


def sample_paths(paths, max_count, rng):
   if len(paths) <= max_count:
      return paths
   indices = rng.choice(len(paths), size=max_count, replace=False)
   return [paths[i] for i in np.sort(indices)]


def compute_sampled_metrics(class_to_paths, max_images_per_class):
   rng = np.random.default_rng(RANDOM_SEED)
   rows = []

   for class_name, paths in class_to_paths.items():
      selected_paths = sample_paths(paths, max_images_per_class, rng)
      for image_path in selected_paths:
         img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
         if img is None:
            continue

         height, width = img.shape
         mean_intensity = float(np.mean(img))
         std_intensity = float(np.std(img))
         edges = cv2.Canny(img, 100, 200)
         edge_density = float(np.mean(edges > 0))
         sharpness = float(cv2.Laplacian(img, cv2.CV_64F).var())

         rows.append(
            {
               "class": class_name,
               "image_path": str(image_path),
               "width": int(width),
               "height": int(height),
               "mean_intensity": mean_intensity,
               "std_intensity": std_intensity,
               "edge_density": edge_density,
               "sharpness": sharpness,
            }
         )

   return pd.DataFrame(rows)


def build_metrics_summary(df_metrics):
   if df_metrics.empty:
      return pd.DataFrame()

   summary = (
      df_metrics.groupby("class")
      .agg(
         sampled_images=("class", "count"),
         width_mean=("width", "mean"),
         height_mean=("height", "mean"),
         mean_intensity_mean=("mean_intensity", "mean"),
         mean_intensity_std=("mean_intensity", "std"),
         edge_density_mean=("edge_density", "mean"),
         sharpness_mean=("sharpness", "mean"),
      )
      .reset_index()
   )

   numeric_cols = [
      "width_mean",
      "height_mean",
      "mean_intensity_mean",
      "mean_intensity_std",
      "edge_density_mean",
      "sharpness_mean",
   ]
   summary[numeric_cols] = summary[numeric_cols].round(4)
   return summary


def plot_intensity_histogram(class_to_paths, max_images_per_class):
   rng = np.random.default_rng(RANDOM_SEED)
   plt.figure(figsize=(10, 6))

   for class_name, paths in class_to_paths.items():
      selected_paths = sample_paths(paths, max_images_per_class, rng)
      total_hist = np.zeros(256, dtype=np.float64)

      for image_path in selected_paths:
         img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
         if img is None:
            continue
         hist, _ = np.histogram(img, bins=256, range=(0, 256))
         total_hist += hist

      if total_hist.sum() > 0:
         total_hist = total_hist / total_hist.sum()
      plt.plot(total_hist, label=class_name, linewidth=2)

   plt.title("Normalized Pixel Intensity Histogram by Class")
   plt.xlabel("Pixel Intensity (0-255)")
   plt.ylabel("Normalized Frequency")
   plt.legend()
   plt.tight_layout()
   plt.savefig(INTENSITY_HIST_PNG_PATH, dpi=220)
   plt.show()


def plot_metric_boxplot(df_metrics, metric_col, title, y_label, output_path):
   if df_metrics.empty:
      return

   classes = sorted(df_metrics["class"].unique())
   data = [df_metrics[df_metrics["class"] == cls][metric_col].values for cls in classes]

   plt.figure(figsize=(8, 5))
   plt.boxplot(data, tick_labels=classes, patch_artist=True)
   plt.title(title)
   plt.ylabel(y_label)
   plt.tight_layout()
   plt.savefig(output_path, dpi=220)
   plt.show()


def plot_metrics_correlation(df_metrics):
   if df_metrics.empty:
      return

   numeric_cols = ["width", "height", "mean_intensity", "std_intensity", "edge_density", "sharpness"]
   corr = df_metrics[numeric_cols].corr(numeric_only=True)

   plt.figure(figsize=(7, 6))
   im = plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
   plt.colorbar(im)
   plt.xticks(np.arange(len(numeric_cols)), numeric_cols, rotation=45, ha="right")
   plt.yticks(np.arange(len(numeric_cols)), numeric_cols)
   plt.title("Correlation Heatmap (Sampled Image Metrics)")
   plt.tight_layout()
   plt.savefig(CORRELATION_PNG_PATH, dpi=220)
   plt.show()


def apply_adversarial_noise(image, epsilon=0.01):
   """Simulates a basic adversarial perturbation."""
   noise = np.random.normal(0, epsilon, image.shape)
   perturbed_image = image + noise
   return np.clip(perturbed_image, 0, 1)


def main():
   print("=== CIFAKE Analysis Started ===")
   print(f"Project directory: {PROJECT_DIR}")
   print(f"Dataset path: {BASE_PATH}")

   class_to_paths = get_class_image_paths(BASE_PATH)
   df_counts, total_images = build_count_table(class_to_paths)

   print("\nClass-wise image counts:")
   print(df_counts.to_string(index=False))
   print(f"\nTotal images: {total_images}")

   df_counts.to_csv(COUNT_CSV_PATH, index=False)
   print(f"Saved table: {COUNT_CSV_PATH}")

   plot_distribution(df_counts)
   print(f"Saved chart: {DISTRIBUTION_PNG_PATH}")

   sample_image = find_first_image(class_to_paths)
   if sample_image is None:
      print("No image found for frequency spectrum analysis.")
   else:
      plot_frequency_spectrum(sample_image)
      print(f"Sample image: {sample_image}")
      print(f"Saved chart: {SPECTRUM_PNG_PATH}")

   print(
      f"\nComputing additional metrics using up to {MAX_IMAGES_PER_CLASS_FOR_METRICS} images per class "
      "(sampled if larger)..."
   )
   df_metrics = compute_sampled_metrics(class_to_paths, MAX_IMAGES_PER_CLASS_FOR_METRICS)
   if df_metrics.empty:
      print("No valid images were processed for additional metrics.")
      print("\nAnalysis completed with limited output.")
      return

   df_metrics.to_csv(SAMPLE_METRICS_CSV_PATH, index=False)
   print(f"Saved table: {SAMPLE_METRICS_CSV_PATH}")

   df_summary = build_metrics_summary(df_metrics)
   df_summary.to_csv(SUMMARY_CSV_PATH, index=False)
   print("\nPer-class sampled metrics summary:")
   print(df_summary.to_string(index=False))
   print(f"Saved table: {SUMMARY_CSV_PATH}")

   plot_intensity_histogram(class_to_paths, MAX_IMAGES_PER_CLASS_FOR_HIST)
   print(f"Saved chart: {INTENSITY_HIST_PNG_PATH}")

   plot_metric_boxplot(
      df_metrics,
      metric_col="edge_density",
      title="Edge Density by Class (Sampled Images)",
      y_label="Edge Density",
      output_path=EDGE_DENSITY_BOX_PNG_PATH,
   )
   print(f"Saved chart: {EDGE_DENSITY_BOX_PNG_PATH}")

   plot_metric_boxplot(
      df_metrics,
      metric_col="sharpness",
      title="Sharpness by Class (Sampled Images)",
      y_label="Variance of Laplacian",
      output_path=SHARPNESS_BOX_PNG_PATH,
   )
   print(f"Saved chart: {SHARPNESS_BOX_PNG_PATH}")

   plot_metrics_correlation(df_metrics)
   print(f"Saved chart: {CORRELATION_PNG_PATH}")

   print("\nAnalysis completed successfully with extended outputs.")


if __name__ == "__main__":
   main()