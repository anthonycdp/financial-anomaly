"""
Utility functions for financial anomaly detection.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from dataclasses import dataclass


# Constants
EPSILON = 1e-8  # Small value to prevent division by zero
DEFAULT_N_ESTIMATORS = 100
DEFAULT_EPOCHS = 50
DEFAULT_CONTAMINATION = 0.05
DEFAULT_THRESHOLD = 3.0


@dataclass
class ClassificationMetrics:
    """Container for classification metrics."""
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    f1_score: float
    accuracy: float

    @property
    def confusion_matrix(self) -> np.ndarray:
        """Return confusion matrix as 2x2 array."""
        return np.array([
            [self.true_negatives, self.false_positives],
            [self.false_negatives, self.true_positives]
        ])


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    """
    Calculate classification metrics from true and predicted labels.

    Args:
        y_true: True binary labels (1 = anomaly, 0 = normal)
        y_pred: Predicted binary labels

    Returns:
        ClassificationMetrics with all metrics calculated
    """
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    true_positives = int(np.sum((y_pred == 1) & (y_true == 1)))
    false_positives = int(np.sum((y_pred == 1) & (y_true == 0)))
    false_negatives = int(np.sum((y_pred == 0) & (y_true == 1)))
    true_negatives = int(np.sum((y_pred == 0) & (y_true == 0)))

    total = len(y_true)

    precision = true_positives / (true_positives + false_positives + EPSILON)
    recall = true_positives / (true_positives + false_negatives + EPSILON)
    f1_score = 2 * precision * recall / (precision + recall + EPSILON)
    accuracy = (true_positives + true_negatives) / (total + EPSILON)

    return ClassificationMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        true_negatives=true_negatives,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        accuracy=accuracy
    )


def extract_feature_columns(
    dataframe: pd.DataFrame,
    exclude_columns: Optional[List[str]] = None
) -> List[str]:
    """
    Extract numeric feature columns from a DataFrame.

    Args:
        dataframe: Input DataFrame
        exclude_columns: Column names to exclude (labels, IDs, etc.)

    Returns:
        List of feature column names
    """
    default_exclude = {'is_anomaly', 'is_true_anomaly', 'label', 'target',
                       'anomaly_score', 'is_predicted_anomaly', 'transaction_id',
                       'account_id', 'merchant_id', 'timestamp'}

    exclude = default_exclude | set(exclude_columns or [])

    numeric_columns = dataframe.select_dtypes(include=[np.number]).columns.tolist()

    return [col for col in numeric_columns if col not in exclude]


def safe_divide(numerator: float, denominator: float) -> float:
    """
    Safely divide two numbers, returning 0 if denominator is zero.

    Args:
        numerator: The numerator
        denominator: The denominator

    Returns:
        Result of division or 0 if denominator is zero
    """
    return numerator / (denominator + EPSILON) if denominator != 0 else 0.0
