# Image Enhancement Lab

Laboratory project for improving low-light images from The Dark Face dataset.

## Setup

```bash
uv sync
```

## Usage

```bash
uv run python src/enhancement.py
```

## Project Structure

```
├── src/enhancement.py      # Main processing script
├── images/
│   ├── selected/           # Input images (4 Dark Face samples)
│   └── processed/          # Output enhanced images
├── results/
│   ├── histograms/         # Visual comparisons
│   └── metrics/            # JSON metrics data
```

## Techniques Implemented

| Category | Techniques |
|----------|------------|
| Intensity Adjustment | Gamma correction, Contrast stretching, Log transform |
| Histogram Processing | Global equalization, CLAHE |
| Arithmetic Operations | Brightness addition, Contrast multiplication |

## Output

- Processed images: `images/processed/`
- Comparison figures: `results/histograms/*_comparison_all.png`
- Metrics: `results/metrics/all_metrics.json`
