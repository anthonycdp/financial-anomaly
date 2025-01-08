#!/usr/bin/env python3
"""
Example demonstrating custom data analysis with the anomaly detection library.

This example shows:
1. Loading your own data
2. Using the preprocessor for feature engineering
3. Saving and loading trained models
4. Generating comprehensive reports
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.preprocessor import DataPreprocessor
from src.isolation_forest_detector import IsolationForestDetector
from src.ensemble_detector import EnsembleDetector
from src.visualizer import AnomalyVisualizer
from src.base_detector import AnomalyResult


def analyze_transactions(df: pd.DataFrame) -> tuple:
    """
    Analyze transaction data for anomalies.

    Args:
        df: DataFrame with transaction data

    Returns:
        Tuple of (preprocessor, detector, result)
    """
    # Step 1: Preprocess
    print("Preprocessing data...")

    # Ensure required columns exist
    required_cols = ['amount']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in data")

    # Add timestamp if not present
    if 'timestamp' not in df.columns:
        df['timestamp'] = pd.date_range(
            start='2023-01-01',
            periods=len(df),
            freq='h'
        )

    # Add account_id if not present
    if 'account_id' not in df.columns:
        df['account_id'] = 'DEFAULT_ACCOUNT'

    preprocessor = DataPreprocessor(
        scaler_type="robust",
        time_features=True,
        rolling_features=True
    )

    X_scaled = preprocessor.fit_transform(df)

    # Step 2: Detect anomalies
    print("Detecting anomalies...")

    detector = EnsembleDetector()
    detector.fit(X_scaled.values)
    result = detector.predict(X_scaled.values)

    return preprocessor, detector, result


def generate_report(
    df: pd.DataFrame,
    result: AnomalyResult,
    output_path: str = None
) -> str:
    """
    Generate a text report of the analysis.

    Args:
        df: Original DataFrame
        result: Detection results
        output_path: Path to save report (optional)

    Returns:
        Report string
    """
    anomalies = df[result.is_anomaly].copy()

    report = []
    report.append("=" * 60)
    report.append("ANOMALY DETECTION REPORT")
    report.append("=" * 60)
    report.append("")

    # Summary statistics
    report.append("SUMMARY")
    report.append("-" * 40)
    report.append(f"Total transactions analyzed: {len(df)}")
    report.append(f"Anomalies detected: {result.anomaly_count}")
    report.append(f"Anomaly rate: {result.anomaly_rate:.2%}")
    report.append("")

    # Anomaly statistics
    if len(anomalies) > 0:
        report.append("ANOMALY STATISTICS")
        report.append("-" * 40)

        if 'amount' in anomalies.columns:
            report.append(f"Amount range: ${anomalies['amount'].min():.2f} - ${anomalies['amount'].max():.2f}")
            report.append(f"Amount mean: ${anomalies['amount'].mean():.2f}")
            report.append(f"Amount median: ${anomalies['amount'].median():.2f}")

        if 'timestamp' in anomalies.columns:
            report.append(f"\nTime range: {anomalies['timestamp'].min()} to {anomalies['timestamp'].max()}")

        report.append("")

        # Top anomalies by score
        report.append("TOP 10 ANOMALIES (by score)")
        report.append("-" * 40)

        anomaly_indices = result.get_anomaly_indices()
        anomaly_scores = result.scores[anomaly_indices]
        top_indices = anomaly_indices[np.argsort(anomaly_scores)[::-1][:10]]

        for i, idx in enumerate(top_indices, 1):
            score = result.scores[idx]
            row = df.iloc[idx]
            amount = row.get('amount', 'N/A')
            timestamp = row.get('timestamp', 'N/A')

            report.append(f"{i}. Score: {score:.4f}, Amount: {amount}, Time: {timestamp}")

    report.append("")
    report.append("=" * 60)

    report_text = "\n".join(report)

    if output_path:
        with open(output_path, 'w') as f:
            f.write(report_text)
        print(f"Report saved to {output_path}")

    return report_text


def main():
    print("=" * 60)
    print("Custom Data Analysis Example")
    print("=" * 60)

    # Generate synthetic data for demonstration
    print("\n[1] Creating sample transaction data...")

    np.random.seed(42)
    n_transactions = 1000

    # Create realistic-looking transaction data
    df = pd.DataFrame({
        'timestamp': pd.date_range('2023-01-01', periods=n_transactions, freq='h'),
        'account_id': np.random.choice(['A001', 'A002', 'A003', 'A004', 'A005'], n_transactions),
        'amount': np.random.lognormal(4, 1, n_transactions).round(2),
        'merchant_category': np.random.choice(
            ['grocery', 'restaurant', 'gas_station', 'online', 'entertainment'],
            n_transactions
        ),
        'location': np.random.choice(['New York', 'Boston', 'Chicago', 'LA'], n_transactions)
    })

    # Inject some anomalies
    anomaly_indices = np.random.choice(n_transactions, size=50, replace=False)
    df.loc[anomaly_indices, 'amount'] = df.loc[anomaly_indices, 'amount'] * np.random.uniform(5, 15, 50)
    df['is_true_anomaly'] = False
    df.loc[anomaly_indices, 'is_true_anomaly'] = True

    print(f"    Created {len(df)} transactions with {df['is_true_anomaly'].sum()} true anomalies")

    # Analyze
    print("\n[2] Running analysis...")
    preprocessor, detector, result = analyze_transactions(df)

    print(f"    Detected {result.anomaly_count} anomalies")

    # Generate report
    print("\n[3] Generating report...")
    output_dir = Path(__file__).parent.parent / 'output'
    output_dir.mkdir(exist_ok=True)

    report = generate_report(
        df,
        result,
        output_path=str(output_dir / 'anomaly_report.txt')
    )

    print("\n" + report)

    # Save model
    print("\n[4] Saving trained model...")
    import joblib

    model_path = output_dir / 'trained_detector.joblib'
    joblib.dump(detector, model_path)
    print(f"    Model saved to {model_path}")

    # Load and verify
    print("\n[5] Verifying saved model...")
    loaded_detector = joblib.load(model_path)
    print(f"    Loaded model: {loaded_detector}")
    print(f"    Detectors: {[d.name for d in loaded_detector.detectors]}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
