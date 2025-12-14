"""
Image Enhancement Laboratory
Techniques for improving low-light images

This module implements three categories of enhancement:
1. Intensity Adjustment Functions
2. Histogram Processing
3. Arithmetic Operations
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# Configure matplotlib for better output
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
IMAGES_ORIGINAL = PROJECT_ROOT / "images" / "selected"  # Use selected Dark Face images
IMAGES_PROCESSED = PROJECT_ROOT / "images" / "processed"
RESULTS_HISTOGRAMS = PROJECT_ROOT / "results" / "histograms"
RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"


def simulate_low_light(image: np.ndarray, factor: float = 0.3) -> np.ndarray:
    """
    Simulate low-light conditions by reducing brightness.
    This creates realistic dark images similar to The Dark Face dataset.

    Args:
        image: Input BGR image
        factor: Brightness reduction factor (0.0-1.0)

    Returns:
        Darkened image
    """
    # Convert to float for precision
    img_float = image.astype(np.float32) / 255.0
    # Apply gamma to simulate low-light (gamma > 1 darkens)
    darkened = np.power(img_float, 2.5) * factor + np.random.normal(0, 0.02, img_float.shape)
    darkened = np.clip(darkened, 0, 1)
    return (darkened * 255).astype(np.uint8)


# ============================================================
# 1. INTENSITY ADJUSTMENT FUNCTIONS
# ============================================================

def gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    """
    Apply gamma correction to adjust image brightness.

    Formula: output = input^(1/gamma)
    - gamma < 1: brightens image (useful for dark images)
    - gamma > 1: darkens image

    Args:
        image: Input BGR image
        gamma: Gamma value (typically 0.3-0.6 for dark images)

    Returns:
        Gamma-corrected image
    """
    # Build lookup table for efficiency
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def contrast_stretching(image: np.ndarray, low_percentile: int = 2, high_percentile: int = 98) -> np.ndarray:
    """
    Linear contrast stretching to expand intensity range.

    Maps the intensity range [low_percentile, high_percentile] to [0, 255].

    Args:
        image: Input BGR image
        low_percentile: Lower percentile for clipping
        high_percentile: Upper percentile for clipping

    Returns:
        Contrast-stretched image
    """
    result = np.zeros_like(image)
    for i in range(3):  # Process each channel
        channel = image[:, :, i]
        p_low = np.percentile(channel, low_percentile)
        p_high = np.percentile(channel, high_percentile)
        if p_high > p_low:
            stretched = np.clip((channel - p_low) * 255.0 / (p_high - p_low), 0, 255)
            result[:, :, i] = stretched.astype(np.uint8)
        else:
            result[:, :, i] = channel
    return result


def logarithmic_transform(image: np.ndarray, c: float = 46.0) -> np.ndarray:
    """
    Apply logarithmic transformation to compress dynamic range.

    Formula: output = c * log(1 + input)
    Useful for images with large dynamic range in dark regions.

    Args:
        image: Input BGR image
        c: Scaling constant (default 46 maps to full range)

    Returns:
        Log-transformed image
    """
    img_float = image.astype(np.float32)
    # Apply log transform
    log_transformed = c * np.log1p(img_float)
    # Normalize to 0-255
    log_transformed = np.clip(log_transformed, 0, 255)
    return log_transformed.astype(np.uint8)


# ============================================================
# 2. HISTOGRAM PROCESSING
# ============================================================

def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Apply global histogram equalization.

    Redistributes intensity values to achieve a uniform histogram,
    improving overall contrast.

    Args:
        image: Input BGR image

    Returns:
        Histogram-equalized image
    """
    # Convert to YUV color space to equalize only luminance
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def clahe_enhancement(image: np.ndarray, clip_limit: float = 3.0, tile_size: int = 8) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Unlike global histogram equalization, CLAHE operates on small regions
    (tiles) and limits contrast amplification to reduce noise.

    Args:
        image: Input BGR image
        clip_limit: Threshold for contrast limiting
        tile_size: Size of grid for local histograms

    Returns:
        CLAHE-enhanced image
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Create CLAHE object
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))

    # Apply CLAHE to L channel
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ============================================================
# 3. ARITHMETIC OPERATIONS
# ============================================================

def brightness_addition(image: np.ndarray, value: int = 50) -> np.ndarray:
    """
    Increase brightness by adding a constant value.

    Formula: output = input + value (clamped to [0, 255])

    Args:
        image: Input BGR image
        value: Brightness increment (positive to brighten)

    Returns:
        Brightness-adjusted image
    """
    # Use numpy for proper saturation arithmetic
    return cv2.add(image, np.full(image.shape, value, dtype=np.uint8))


def contrast_multiplication(image: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """
    Adjust contrast by multiplying intensity values.

    Formula: output = input * factor (clamped to [0, 255])

    Args:
        image: Input BGR image
        factor: Contrast factor (>1 increases contrast, <1 decreases)

    Returns:
        Contrast-adjusted image
    """
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)


def weighted_average(image1: np.ndarray, image2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Blend two images using weighted averaging.

    Formula: output = alpha * image1 + (1 - alpha) * image2

    Useful for combining results from different enhancement techniques.

    Args:
        image1: First image
        image2: Second image
        alpha: Weight for first image (0.0-1.0)

    Returns:
        Blended image
    """
    return cv2.addWeighted(image1, alpha, image2, 1 - alpha, 0)


# ============================================================
# ANALYSIS AND VISUALIZATION
# ============================================================

def calculate_metrics(image: np.ndarray) -> dict:
    """
    Calculate image quality metrics.

    Returns:
        Dictionary with brightness, contrast, and entropy metrics
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    metrics = {
        'mean_brightness': float(np.mean(gray)),
        'std_contrast': float(np.std(gray)),
        'min_intensity': int(np.min(gray)),
        'max_intensity': int(np.max(gray)),
        'dynamic_range': int(np.max(gray) - np.min(gray)),
    }

    # Calculate histogram entropy
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()  # Normalize
    hist = hist[hist > 0]  # Remove zeros for log
    metrics['entropy'] = float(-np.sum(hist * np.log2(hist)))

    return metrics


def plot_histogram_comparison(original: np.ndarray, processed: np.ndarray,
                             title: str, save_path: Path) -> None:
    """
    Create a comparison plot showing original and processed images with histograms.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # Original image
    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Imagen Original')
    axes[0, 0].axis('off')

    # Processed image
    axes[0, 1].imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f'Imagen Procesada\n({title})')
    axes[0, 1].axis('off')

    # Difference (enhanced visibility)
    diff = cv2.absdiff(processed, original)
    diff_enhanced = cv2.convertScaleAbs(diff, alpha=3)
    axes[0, 2].imshow(cv2.cvtColor(diff_enhanced, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title('Diferencia (x3)')
    axes[0, 2].axis('off')

    # Original histogram
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    axes[1, 0].hist(gray_orig.ravel(), 256, [0, 256], color='gray', alpha=0.7)
    axes[1, 0].set_title('Histograma Original')
    axes[1, 0].set_xlabel('Intensidad')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].set_xlim([0, 256])

    # Processed histogram
    gray_proc = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    axes[1, 1].hist(gray_proc.ravel(), 256, [0, 256], color='blue', alpha=0.7)
    axes[1, 1].set_title('Histograma Procesado')
    axes[1, 1].set_xlabel('Intensidad')
    axes[1, 1].set_ylabel('Frecuencia')
    axes[1, 1].set_xlim([0, 256])

    # Overlay histograms
    axes[1, 2].hist(gray_orig.ravel(), 256, [0, 256], color='red', alpha=0.5, label='Original')
    axes[1, 2].hist(gray_proc.ravel(), 256, [0, 256], color='blue', alpha=0.5, label='Procesado')
    axes[1, 2].set_title('Comparación de Histogramas')
    axes[1, 2].set_xlabel('Intensidad')
    axes[1, 2].set_ylabel('Frecuencia')
    axes[1, 2].set_xlim([0, 256])
    axes[1, 2].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def process_image(image_path: Path, output_prefix: str) -> dict:
    """
    Apply all enhancement techniques to an image and save results.

    Returns:
        Dictionary with all metrics for comparison
    """
    # Load image (Dark Face images are already low-light)
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Dark Face images are already low-light, use directly
    dark = original.copy()

    # Save original dark image for reference
    dark_path = IMAGES_PROCESSED / f"{output_prefix}_00_original.png"
    cv2.imwrite(str(dark_path), dark)

    results = {
        'image_name': image_path.name,
        'original_metrics': calculate_metrics(original),
        'dark_metrics': calculate_metrics(dark),  # Same as original for Dark Face
        'techniques': {}
    }

    # Define all enhancement techniques
    techniques = {
        '01_gamma_0.4': lambda img: gamma_correction(img, 0.4),
        '02_gamma_0.5': lambda img: gamma_correction(img, 0.5),
        '03_contrast_stretch': lambda img: contrast_stretching(img),
        '04_log_transform': lambda img: logarithmic_transform(img),
        '05_hist_eq': lambda img: histogram_equalization(img),
        '06_clahe': lambda img: clahe_enhancement(img),
        '07_brightness_add': lambda img: brightness_addition(img, 60),
        '08_contrast_mult': lambda img: contrast_multiplication(img, 1.8),
    }

    # Apply each technique
    for technique_name, technique_func in techniques.items():
        try:
            enhanced = technique_func(dark)

            # Save processed image
            processed_path = IMAGES_PROCESSED / f"{output_prefix}_{technique_name}.jpg"
            cv2.imwrite(str(processed_path), enhanced)

            # Generate histogram comparison
            hist_path = RESULTS_HISTOGRAMS / f"{output_prefix}_{technique_name}_hist.png"
            readable_name = technique_name.split('_', 1)[1].replace('_', ' ').title()
            plot_histogram_comparison(dark, enhanced, readable_name, hist_path)

            # Store metrics
            results['techniques'][technique_name] = {
                'metrics': calculate_metrics(enhanced),
                'image_path': str(processed_path),
                'histogram_path': str(hist_path)
            }

            print(f"  Processed: {technique_name}")

        except Exception as e:
            print(f"  Error in {technique_name}: {e}")

    # Create combined enhancement (weighted average of best techniques)
    gamma_enhanced = gamma_correction(dark, 0.45)
    clahe_enhanced = clahe_enhancement(dark)
    combined = weighted_average(gamma_enhanced, clahe_enhanced, 0.5)

    combined_path = IMAGES_PROCESSED / f"{output_prefix}_09_combined.jpg"
    cv2.imwrite(str(combined_path), combined)

    hist_path = RESULTS_HISTOGRAMS / f"{output_prefix}_09_combined_hist.png"
    plot_histogram_comparison(dark, combined, "Combinado (Gamma + CLAHE)", hist_path)

    results['techniques']['09_combined'] = {
        'metrics': calculate_metrics(combined),
        'image_path': str(combined_path),
        'histogram_path': str(hist_path)
    }

    return results


def create_comparison_figure(image_prefix: str) -> None:
    """
    Create a comprehensive comparison figure showing all techniques.
    """
    techniques = [
        ('00_original', 'Imagen Original'),
        ('01_gamma_0.4', 'Gamma (γ=0.4)'),
        ('02_gamma_0.5', 'Gamma (γ=0.5)'),
        ('03_contrast_stretch', 'Estiramiento Contraste'),
        ('04_log_transform', 'Transformación Log'),
        ('05_hist_eq', 'Ecualización Hist.'),
        ('06_clahe', 'CLAHE'),
        ('07_brightness_add', 'Adición Brillo'),
        ('08_contrast_mult', 'Multiplicación Contraste'),
        ('09_combined', 'Combinado'),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()

    for idx, (suffix, title) in enumerate(techniques):
        # Check for both .jpg and .png extensions
        img_path = IMAGES_PROCESSED / f"{image_prefix}_{suffix}.jpg"
        if not img_path.exists():
            img_path = IMAGES_PROCESSED / f"{image_prefix}_{suffix}.png"
        if img_path.exists():
            img = cv2.imread(str(img_path))
            axes[idx].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[idx].set_title(title, fontsize=10)
        axes[idx].axis('off')

    plt.suptitle(f'Comparación de Técnicas de Mejora - {image_prefix}', fontsize=14)
    plt.tight_layout()

    save_path = RESULTS_HISTOGRAMS / f"{image_prefix}_comparison_all.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main processing pipeline."""
    print("=" * 60)
    print("LABORATORIO DE MEJORA DE IMAGEN")
    print("Técnicas de procesamiento para imágenes con poca luz")
    print("=" * 60)

    # Ensure output directories exist
    IMAGES_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS_HISTOGRAMS.mkdir(parents=True, exist_ok=True)
    RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

    # Get all images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images = [f for f in IMAGES_ORIGINAL.iterdir()
              if f.suffix.lower() in image_extensions]

    if not images:
        print("No images found in", IMAGES_ORIGINAL)
        return

    print(f"\nFound {len(images)} images to process:")
    for img in images:
        print(f"  - {img.name}")

    all_results = {}

    for img_path in images:
        print(f"\nProcessing: {img_path.name}")
        prefix = img_path.stem

        try:
            results = process_image(img_path, prefix)
            all_results[prefix] = results

            # Create comparison figure
            create_comparison_figure(prefix)
            print(f"  Created comparison figure")

        except Exception as e:
            print(f"  Error processing {img_path.name}: {e}")

    # Save all metrics to JSON
    metrics_path = RESULTS_METRICS / "all_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nMetrics saved to: {metrics_path}")

    # Create summary table
    print("\n" + "=" * 60)
    print("RESUMEN DE MÉTRICAS")
    print("=" * 60)

    for img_name, data in all_results.items():
        print(f"\n{img_name}:")
        print(f"  Original - Brillo: {data['original_metrics']['mean_brightness']:.1f}, "
              f"Contraste: {data['original_metrics']['std_contrast']:.1f}")
        print(f"  Oscura   - Brillo: {data['dark_metrics']['mean_brightness']:.1f}, "
              f"Contraste: {data['dark_metrics']['std_contrast']:.1f}")

        print("  Técnicas aplicadas:")
        for tech_name, tech_data in data['techniques'].items():
            m = tech_data['metrics']
            print(f"    {tech_name}: Brillo={m['mean_brightness']:.1f}, "
                  f"Contraste={m['std_contrast']:.1f}, Rango={m['dynamic_range']}")

    print("\n" + "=" * 60)
    print("Procesamiento completado")
    print("=" * 60)


if __name__ == "__main__":
    main()
