# Financial Anomaly Detection

A comprehensive Python library for detecting anomalies in financial transactions using multiple machine learning and statistical methods.

## Overview

This project provides a complete framework for financial anomaly detection, including:

- **Multiple Detection Methods**: Isolation Forest, Autoencoder, and Statistical approaches
- **Ensemble Detection**: Combine multiple methods for more robust detection
- **Data Preprocessing**: Comprehensive feature engineering for financial data
- **Visualization**: Rich visualization tools for result analysis
- **CLI Interface**: Command-line tools for easy usage

## Features

### Detection Methods

| Method | Description | Best For |
|--------|-------------|----------|
| **Isolation Forest** | Tree-based anomaly detection | General-purpose, high-dimensional data |
| **Autoencoder** | Neural network reconstruction error | Complex patterns, non-linear relationships |
| **Statistical** | Z-score, IQR, MAD methods | Simple, interpretable detection |
| **Ensemble** | Combines multiple methods | Robust, production-ready detection |

### Key Capabilities

- 🔄 **Data Preprocessing**: Automatic feature engineering for time-series financial data
- 📊 **Multiple Algorithms**: Choose the best method for your use case
- 🎯 **Ensemble Voting**: Combine detectors for improved accuracy
- 📈 **Visualization**: Generate reports and charts automatically
- 🧪 **Well-Tested**: Comprehensive unit tests included
- 📦 **Easy to Use**: Simple API and CLI tools

## Installation

### Prerequisites

- Python 3.8+ (tested with 3.13)
- pip or conda

### Install Dependencies

```bash
cd financial-anomaly
pip install -r requirements.txt
```

### Optional: PyTorch for Autoencoder

For the full Autoencoder implementation (recommended):

```bash
pip install torch
```

The library will fall back to a PCA-based approximation if PyTorch is not available.

## Quick Start

### Python API

```python
from src.data_generator import load_sample_data
from src.preprocessor import DataPreprocessor
from src.ensemble_detector import EnsembleDetector

# Load sample data
df = load_sample_data(n_samples=5000, anomaly_rate=0.05)

# Prepare features
feature_cols = ['amount', 'hour', 'day_of_week', 'amount_zscore']
X = df[feature_cols].fillna(0).values

# Preprocess
preprocessor = DataPreprocessor(scaler_type="robust")
X_scaled = preprocessor.fit_transform(pd.DataFrame(X, columns=feature_cols))

# Detect anomalies
detector = EnsembleDetector()
detector.fit(X_scaled.values)
result = detector.predict(X_scaled.values)

print(f"Found {result.anomaly_count} anomalies")
```

### Command Line Interface

```bash
# Run demo with synthetic data
python main.py demo --samples 5000

# Detect anomalies in your data
python main.py detect --input transactions.csv --output results.csv --method ensemble

# Generate analysis report
python main.py analyze --input results.csv --report analysis.txt
```

## Usage Examples

### 1. Basic Anomaly Detection

```python
from src.isolation_forest_detector import IsolationForestDetector

# Initialize detector
detector = IsolationForestDetector(
    n_estimators=100,
    contamination=0.05,  # Expect 5% anomalies
    random_state=42
)

# Fit and predict
detector.fit(X_train)
result = detector.predict(X_test)

# Access results
print(result.summary())
anomaly_indices = result.get_anomaly_indices()
```

### 2. Using Multiple Methods

```python
from src.statistical_detector import StatisticalDetector
from src.autoencoder_detector import AutoencoderDetector

# Statistical method (fast, interpretable)
stat_detector = StatisticalDetector(method="zscore", threshold=3.0)

# Autoencoder (captures complex patterns)
ae_detector = AutoencoderDetector(
    encoding_dim=8,
    epochs=100,
    threshold_percentile=95
)

# Compare results
stat_result = stat_detector.fit_predict(X)
ae_result = ae_detector.fit_predict(X)
```

### 3. Ensemble Detection

```python
from src.ensemble_detector import EnsembleDetector

# Use default ensemble (Isolation Forest + Autoencoder + Statistical)
ensemble = EnsembleDetector(voting="soft")
ensemble.fit(X)

result = ensemble.predict(X)

# Get agreement between detectors
agreement = ensemble.get_detector_agreement()

# Get summary of each detector
summary_df = ensemble.summary()
```

### 4. Feature Engineering

```python
from src.preprocessor import DataPreprocessor

preprocessor = DataPreprocessor(
    scaler_type="robust",      # Robust to outliers
    handle_missing="median",    # Fill missing with median
    time_features=True,         # Engineer time-based features
    rolling_features=True       # Add rolling statistics
)

# Fit and transform
X_processed = preprocessor.fit_transform(df)

# View engineered features
print(preprocessor.get_feature_names())
```

### 5. Visualization

```python
from src.visualizer import AnomalyVisualizer

visualizer = AnomalyVisualizer()

# Score distribution
fig = visualizer.plot_scores(result)
fig.savefig('scores.png')

# Time series with anomalies
fig = visualizer.plot_time_series(data, result, timestamps=timestamps)
fig.savefig('timeseries.png')

# Detector comparison
fig = visualizer.plot_detector_comparison({
    'IF': if_result,
    'AE': ae_result,
    'Stat': stat_result
})
fig.savefig('comparison.png')

# Full dashboard
fig = visualizer.create_dashboard(data, result, y_true=labels)
fig.savefig('dashboard.png')
```

## Project Structure

```
financial-anomaly/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── base_detector.py         # Base classes and result container
│   ├── isolation_forest_detector.py
│   ├── autoencoder_detector.py
│   ├── statistical_detector.py
│   ├── ensemble_detector.py
│   ├── preprocessor.py          # Data preprocessing utilities
│   ├── visualizer.py            # Visualization tools
│   ├── data_generator.py        # Sample data generation
│   └── utils.py                 # Utility functions and constants
├── tests/
│   ├── __init__.py
│   └── test_detectors.py        # Unit tests
├── examples/
│   ├── basic_detection.py       # Basic usage example
│   └── custom_data.py           # Custom data analysis
├── notebooks/
│   └── demo_notebook.ipynb      # Interactive demo
├── data/                        # Sample data files
├── output/                      # Generated outputs
├── main.py                      # CLI entry point
├── requirements.txt
├── LICENSE
└── README.md
```

## Detection Methods Explained

### Isolation Forest

Isolation Forest works by randomly selecting a feature and split value to isolate observations. Anomalies are easier to isolate and thus have shorter average path lengths.

**Pros:**
- Fast training and prediction
- Handles high-dimensional data well
- No assumptions about data distribution

**Cons:**
- May struggle with clustered anomalies
- Less effective on very small datasets

### Autoencoder

Autoencoders learn to reconstruct normal data. Anomalies have higher reconstruction error since they differ from the learned patterns.

**Pros:**
- Captures complex, non-linear relationships
- Can learn subtle patterns
- Latent space useful for visualization

**Cons:**
- Requires more training data
- Slower training
- Needs hyperparameter tuning

### Statistical Methods

Simple statistical tests based on deviation from normal behavior.

| Method | Description |
|--------|-------------|
| Z-Score | Flags points beyond N standard deviations |
| IQR | Uses interquartile range bounds |
| MAD | Median Absolute Deviation (robust) |
| Percentile | Flags points outside percentile bounds |

**Pros:**
- Very fast
- Interpretable
- No training required

**Cons:**
- Assumes specific distributions
- May miss complex patterns

## Performance Tips

1. **Scale your data**: Use `DataPreprocessor` to normalize features
2. **Tune contamination**: Set based on your expected anomaly rate
3. **Use ensemble**: Combines strengths of multiple methods
4. **Feature engineering**: Add domain-specific features for better detection
5. **Cross-validation**: Validate threshold settings on held-out data

## API Reference

### AnomalyResult

```python
@dataclass
class AnomalyResult:
    is_anomaly: np.ndarray      # Boolean anomaly flags
    scores: np.ndarray          # Anomaly scores (higher = more anomalous)
    threshold: float            # Threshold used
    method: str                 # Detection method name
    metadata: Dict[str, Any]    # Additional information
```

### BaseDetector

All detectors inherit from `BaseDetector`:

```python
class BaseDetector:
    def fit(self, X: np.ndarray) -> 'BaseDetector'
    def predict(self, X: np.ndarray) -> AnomalyResult
    def fit_predict(self, X: np.ndarray) -> AnomalyResult
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Example Output

```
Anomaly Detection Results (Ensemble)
==================================================
Total samples: 5000
Anomalies detected: 247
Anomaly rate: 4.94%
Score range: [0.0234, 0.9876]
Threshold: 0.5000
```

## License

MIT License - See LICENSE file for details.

## Contributing

Contributions welcome! Please read the contributing guidelines first.

## Acknowledgments

- scikit-learn for machine learning components
- PyTorch for neural network implementation
- matplotlib for visualization
