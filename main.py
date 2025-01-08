#!/usr/bin/env python3
"""
Financial Anomaly Detection - Command Line Interface.

Usage:
    python main.py detect --input data.csv --output results.csv
    python main.py analyze --input data.csv --report report.txt
    python main.py demo --samples 5000
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from src.data_generator import load_sample_data
from src.preprocessor import DataPreprocessor
from src.isolation_forest_detector import IsolationForestDetector
from src.statistical_detector import StatisticalDetector
from src.autoencoder_detector import AutoencoderDetector
from src.ensemble_detector import EnsembleDetector
from src.visualizer import AnomalyVisualizer
from src.utils import (
    extract_feature_columns,
    calculate_metrics,
    DEFAULT_N_ESTIMATORS,
    DEFAULT_EPOCHS,
    DEFAULT_CONTAMINATION,
    DEFAULT_THRESHOLD
)


def _load_data(filepath: str) -> pd.DataFrame:
    """Load data from file based on extension."""
    if filepath.endswith('.parquet'):
        return pd.read_parquet(filepath)
    return pd.read_csv(filepath)


def _save_data(dataframe: pd.DataFrame, filepath: str) -> None:
    """Save dataframe to file based on extension."""
    if filepath.endswith('.parquet'):
        dataframe.to_parquet(filepath, index=False)
    else:
        dataframe.to_csv(filepath, index=False)


def _create_detector(method: str, args) -> object:
    """Create detector instance based on method name."""
    detectors = {
        'isolation_forest': lambda: IsolationForestDetector(
            n_estimators=args.n_estimators,
            contamination=args.contamination
        ),
        'statistical': lambda: StatisticalDetector(
            method=args.stat_method,
            threshold=args.threshold
        ),
        'autoencoder': lambda: AutoencoderDetector(
            encoding_dim=args.encoding_dim,
            epochs=args.epochs
        ),
        'ensemble': lambda: EnsembleDetector()
    }

    if method not in detectors:
        raise ValueError(f"Unknown method: {method}")

    return detectors[method]()


def detect_anomalies(args):
    """Run anomaly detection on input data."""
    print(f"Loading data from {args.input}...")
    dataframe = _load_data(args.input)
    print(f"Loaded {len(dataframe)} records")

    feature_columns = extract_feature_columns(dataframe)
    print(f"Using features: {feature_columns}")

    features = dataframe[feature_columns].fillna(0).values

    print("Preprocessing data...")
    preprocessor = DataPreprocessor(scaler_type=args.scaler)
    scaled_features = preprocessor.fit_transform(
        pd.DataFrame(features, columns=feature_columns)
    )

    print(f"Running {args.method} detection...")
    detector = _create_detector(args.method, args)
    detector.fit(scaled_features.values)
    result = detector.predict(scaled_features.values)

    print(f"Detected {result.anomaly_count} anomalies ({result.anomaly_rate:.2%})")

    dataframe['anomaly_score'] = result.scores
    dataframe['is_predicted_anomaly'] = result.is_anomaly
    _save_data(dataframe, args.output)
    print(f"Results saved to {args.output}")

    if args.visualize:
        _generate_visualization(result, Path(args.output).parent)


def _generate_visualization(result, output_dir: Path) -> None:
    """Generate and save visualizations."""
    print("Generating visualizations...")
    visualizer = AnomalyVisualizer()
    fig = visualizer.plot_scores(result)
    fig.savefig(output_dir / 'score_distribution.png')
    print(f"Saved visualization to {output_dir}")


def generate_report(args):
    """Generate analysis report."""
    print(f"Loading data from {args.input}...")
    dataframe = pd.read_csv(args.input)

    feature_columns = extract_feature_columns(dataframe)
    features = dataframe[feature_columns].fillna(0).values

    preprocessor = DataPreprocessor()
    scaled_features = preprocessor.fit_transform(
        pd.DataFrame(features, columns=feature_columns)
    )

    detector = EnsembleDetector()
    detector.fit(scaled_features.values)
    result = detector.predict(scaled_features.values)

    report = _build_report(dataframe, result, feature_columns, args.input)

    with open(args.report, 'w') as f:
        f.write(report)

    print(report)
    print(f"\nReport saved to {args.report}")


def _build_report(dataframe, result, feature_columns, input_path: str) -> str:
    """Build analysis report string."""
    lines = [
        "=" * 60,
        "ANOMALY DETECTION ANALYSIS REPORT",
        "=" * 60,
        "",
        f"Input file: {input_path}",
        f"Total records: {len(dataframe)}",
        f"Features used: {len(feature_columns)}",
        "",
        "DETECTION RESULTS",
        "-" * 40,
        f"Anomalies detected: {result.anomaly_count}",
        f"Anomaly rate: {result.anomaly_rate:.2%}",
        f"Score range: [{result.scores.min():.4f}, {result.scores.max():.4f}]",
        f"Score mean: {result.scores.mean():.4f}",
        f"Score std: {result.scores.std():.4f}",
        ""
    ]

    if _has_labels(dataframe):
        metrics = _calculate_label_metrics(dataframe, result)
        lines.extend(_format_metrics_section(metrics))

    lines.extend(_format_top_anomalies(result))
    lines.extend(["", "=" * 60])

    return "\n".join(lines)


def _has_labels(dataframe: pd.DataFrame) -> bool:
    """Check if dataframe contains true labels."""
    return 'is_anomaly' in dataframe.columns or 'is_true_anomaly' in dataframe.columns


def _calculate_label_metrics(dataframe, result):
    """Calculate metrics when true labels are available."""
    label_column = 'is_anomaly' if 'is_anomaly' in dataframe.columns else 'is_true_anomaly'
    y_true = dataframe[label_column].values.astype(int)
    y_pred = result.is_anomaly.astype(int)
    return calculate_metrics(y_true, y_pred)


def _format_metrics_section(metrics) -> list:
    """Format metrics section for report."""
    return [
        "EVALUATION METRICS",
        "-" * 40,
        f"True Positives: {metrics.true_positives}",
        f"False Positives: {metrics.false_positives}",
        f"False Negatives: {metrics.false_negatives}",
        f"True Negatives: {metrics.true_negatives}",
        f"Precision: {metrics.precision:.4f}",
        f"Recall: {metrics.recall:.4f}",
        f"F1 Score: {metrics.f1_score:.4f}",
        f"Accuracy: {metrics.accuracy:.4f}",
        ""
    ]


def _format_top_anomalies(result) -> list:
    """Format top anomalies section for report."""
    anomaly_indices = result.get_anomaly_indices()

    if len(anomaly_indices) == 0:
        return []

    top_indices = anomaly_indices[
        np.argsort(result.scores[anomaly_indices])[::-1][:10]
    ]

    lines = ["TOP 10 ANOMALIES", "-" * 40]
    for rank, idx in enumerate(top_indices, 1):
        lines.append(f"{rank}. Index {idx}: Score={result.scores[idx]:.4f}")

    return lines


DEMO_FEATURE_COLUMNS = [
    'amount', 'hour', 'day_of_week', 'is_weekend',
    'amount_zscore', 'time_since_last_secs'
]


def run_demo(args):
    """Run demonstration with synthetic data."""
    _print_demo_header(args.samples)

    transactions = load_sample_data(n_samples=args.samples, anomaly_rate=DEFAULT_CONTAMINATION)
    true_labels = transactions['is_anomaly'].values.astype(int)
    print(f"True anomaly rate: {transactions['is_anomaly'].mean():.2%}")

    features = transactions[DEMO_FEATURE_COLUMNS].fillna(0).values

    print("\nPreprocessing data...")
    preprocessor = DataPreprocessor(scaler_type="robust")
    scaled_features = preprocessor.fit_transform(
        pd.DataFrame(features, columns=DEMO_FEATURE_COLUMNS)
    )

    results = _run_all_detectors(scaled_features.values)
    _print_detector_comparison(results, true_labels)
    _generate_demo_visualizations(results)

    print("\nDemo complete!")
    print("=" * 60)


def _print_demo_header(sample_count: int) -> None:
    """Print demo header."""
    print("=" * 60)
    print("Financial Anomaly Detection - Demo")
    print("=" * 60)
    print(f"\nGenerating {sample_count} sample transactions...")


def _run_all_detectors(features):
    """Run all detection methods and return results."""
    print("\nComparing detection methods...")
    print("-" * 50)

    detectors = {
        'Isolation Forest': IsolationForestDetector(
            n_estimators=DEFAULT_N_ESTIMATORS,
            contamination=DEFAULT_CONTAMINATION
        ),
        'Statistical': StatisticalDetector(
            method="zscore",
            threshold=DEFAULT_THRESHOLD
        ),
        'Autoencoder': AutoencoderDetector(
            encoding_dim=4,
            epochs=30,
            verbose=False
        ),
        'Ensemble': EnsembleDetector()
    }

    results = {}
    for name, detector in detectors.items():
        detector.fit(features)
        results[name] = detector.predict(features)

    return results


def _print_detector_comparison(results, true_labels) -> None:
    """Print comparison table of detector results."""
    print(f"\n{'Method':<20} {'Anomalies':>12} {'Precision':>12} {'Recall':>12} {'F1':>12}")
    print("-" * 68)

    for name, result in results.items():
        predicted_labels = result.is_anomaly.astype(int)
        metrics = calculate_metrics(true_labels, predicted_labels)

        print(f"{name:<20} {result.anomaly_count:>12} "
              f"{metrics.precision:>12.4f} {metrics.recall:>12.4f} "
              f"{metrics.f1_score:>12.4f}")


def _generate_demo_visualizations(results) -> None:
    """Generate and save demo visualizations."""
    output_dir = Path('output')
    output_dir.mkdir(exist_ok=True)

    print(f"\nGenerating visualizations in {output_dir}/...")
    visualizer = AnomalyVisualizer()

    score_fig = visualizer.plot_scores(
        results['Ensemble'],
        title="Ensemble Score Distribution"
    )
    score_fig.savefig(output_dir / 'demo_score_distribution.png')
    plt.close(score_fig)

    comparison_fig = visualizer.plot_detector_comparison(
        results,
        title="Demo: Detector Comparison"
    )
    comparison_fig.savefig(output_dir / 'demo_detector_comparison.png')
    plt.close(comparison_fig)


def main():
    parser = argparse.ArgumentParser(
        description='Financial Anomaly Detection CLI'
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    _setup_detect_parser(subparsers)
    _setup_analyze_parser(subparsers)
    _setup_demo_parser(subparsers)

    args = parser.parse_args()

    commands = {
        'detect': lambda: detect_anomalies(args),
        'analyze': lambda: generate_report(args),
        'demo': lambda: run_demo(args)
    }

    if args.command in commands:
        commands[args.command]()
    else:
        parser.print_help()


def _setup_detect_parser(subparsers) -> None:
    """Configure the detect command parser."""
    parser = subparsers.add_parser('detect', help='Detect anomalies in data')
    parser.add_argument('--input', '-i', required=True, help='Input data file')
    parser.add_argument('--output', '-o', required=True, help='Output results file')
    parser.add_argument('--method', '-m', default='ensemble',
                        choices=['isolation_forest', 'statistical', 'autoencoder', 'ensemble'],
                        help='Detection method')
    parser.add_argument('--scaler', default='robust',
                        choices=['standard', 'minmax', 'robust'],
                        help='Scaler type')
    parser.add_argument('--contamination', type=float, default=DEFAULT_CONTAMINATION,
                        help='Expected anomaly rate')
    parser.add_argument('--n-estimators', type=int, default=DEFAULT_N_ESTIMATORS,
                        help='Number of trees (Isolation Forest)')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD,
                        help='Threshold for statistical methods')
    parser.add_argument('--stat-method', default='zscore',
                        choices=['zscore', 'iqr', 'mad', 'percentile'],
                        help='Statistical method')
    parser.add_argument('--encoding-dim', type=int, default=8,
                        help='Encoding dimension (Autoencoder)')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS,
                        help='Training epochs (Autoencoder)')
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Generate visualizations')


def _setup_analyze_parser(subparsers) -> None:
    """Configure the analyze command parser."""
    parser = subparsers.add_parser('analyze', help='Generate analysis report')
    parser.add_argument('--input', '-i', required=True, help='Input data file')
    parser.add_argument('--report', '-r', required=True, help='Report output file')


def _setup_demo_parser(subparsers) -> None:
    """Configure the demo command parser."""
    parser = subparsers.add_parser('demo', help='Run demo with synthetic data')
    parser.add_argument('--samples', '-n', type=int, default=5000,
                        help='Number of samples to generate')


if __name__ == '__main__':
    main()
