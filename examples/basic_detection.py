#!/usr/bin/env python3
"""
Basic example demonstrating anomaly detection on financial transactions.

This example shows:
1. Loading sample financial data
2. Preprocessing the data
3. Detecting anomalies using multiple methods
4. Visualizing the results
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_generator import load_sample_data
from src.preprocessor import DataPreprocessor
from src.isolation_forest_detector import IsolationForestDetector
from src.statistical_detector import StatisticalDetector
from src.autoencoder_detector import AutoencoderDetector
from src.ensemble_detector import EnsembleDetector
from src.visualizer import AnomalyVisualizer


def main():
    print("=" * 60)
    print("Financial Anomaly Detection - Basic Example")
    print("=" * 60)

    # Step 1: Load sample data
    print("\n[1] Loading sample financial transaction data...")
    df = load_sample_data(n_samples=5000, anomaly_rate=0.05, random_state=42)

    print(f"    Loaded {len(df)} transactions")
    print(f"    Features: {list(df.columns)}")
    print(f"    Anomaly rate: {df['is_anomaly'].mean():.2%}")

    # Step 2: Prepare features
    print("\n[2] Preparing features...")
    feature_cols = [
        'amount', 'hour', 'day_of_week', 'is_weekend',
        'amount_zscore', 'time_since_last_secs'
    ]

    X = df[feature_cols].fillna(0).values
    y = df['is_anomaly'].values.astype(int)

    print(f"    Feature matrix shape: {X.shape}")
    print(f"    True anomalies: {y.sum()}")

    # Step 3: Preprocessing
    print("\n[3] Preprocessing data...")
    preprocessor = DataPreprocessor(scaler_type="robust")
    X_scaled = preprocessor.fit_transform(pd.DataFrame(X, columns=feature_cols))

    print(f"    Scaled feature matrix shape: {X_scaled.shape}")

    # Step 4: Train individual detectors
    print("\n[4] Training individual detectors...")

    # Isolation Forest
    print("    - Training Isolation Forest...")
    if_detector = IsolationForestDetector(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )
    if_detector.fit(X_scaled.values)
    if_result = if_detector.predict(X_scaled.values)

    # Statistical (Z-Score)
    print("    - Training Statistical detector...")
    stat_detector = StatisticalDetector(
        method="zscore",
        threshold=3.0
    )
    stat_detector.fit(X_scaled.values)
    stat_result = stat_detector.predict(X_scaled.values)

    # Autoencoder
    print("    - Training Autoencoder...")
    ae_detector = AutoencoderDetector(
        encoding_dim=4,
        epochs=50,
        verbose=False
    )
    ae_detector.fit(X_scaled.values)
    ae_result = ae_detector.predict(X_scaled.values)

    # Step 5: Ensemble detector
    print("\n[5] Training Ensemble detector...")
    ensemble = EnsembleDetector(voting="soft")
    ensemble.fit(X_scaled.values)
    ensemble_result = ensemble.predict(X_scaled.values)

    # Step 6: Compare results
    print("\n[6] Detection Results Summary:")
    print("-" * 50)

    results = {
        'Isolation Forest': if_result,
        'Statistical (Z-Score)': stat_result,
        'Autoencoder': ae_result,
        'Ensemble': ensemble_result
    }

    for name, result in results.items():
        # Calculate metrics
        tp = np.sum((result.is_anomaly) & (y == 1))
        fp = np.sum((result.is_anomaly) & (y == 0))
        fn = np.sum((~result.is_anomaly) & (y == 1))
        tn = np.sum((~result.is_anomaly) & (y == 0))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print(f"\n    {name}:")
        print(f"      Anomalies detected: {result.anomaly_count}")
        print(f"      Precision: {precision:.3f}")
        print(f"      Recall: {recall:.3f}")
        print(f"      F1 Score: {f1:.3f}")

    # Step 7: Visualizations
    print("\n[7] Generating visualizations...")
    visualizer = AnomalyVisualizer()

    # Score distribution
    fig_scores = visualizer.plot_scores(
        ensemble_result,
        title="Ensemble Detector - Score Distribution"
    )
    fig_scores.savefig(Path(__file__).parent.parent / 'output' / 'score_distribution.png')

    # Detector comparison
    fig_comparison = visualizer.plot_detector_comparison(
        {'Isolation Forest': if_result, 'Statistical': stat_result,
         'Autoencoder': ae_result, 'Ensemble': ensemble_result},
        title="Detector Comparison"
    )
    fig_comparison.savefig(Path(__file__).parent.parent / 'output' / 'detector_comparison.png')

    print("    Visualizations saved to output/")

    # Step 8: Feature importance
    print("\n[8] Feature Importance (Isolation Forest):")
    # Get actual feature names from preprocessor (includes engineered features)
    actual_feature_names = preprocessor.get_feature_names()
    importance_df = if_detector.get_feature_importance_df(actual_feature_names)
    print(importance_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    # Create output directory
    output_dir = Path(__file__).parent.parent / 'output'
    output_dir.mkdir(exist_ok=True)

    main()
