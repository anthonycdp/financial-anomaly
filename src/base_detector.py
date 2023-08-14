"""
Base classes for anomaly detection.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd
from datetime import datetime


@dataclass
class AnomalyResult:
    """
    Container for anomaly detection results.

    Attributes:
        is_anomaly: Boolean array indicating anomalies
        scores: Anomaly scores (higher = more anomalous)
        threshold: Threshold used for classification
        method: Name of the detection method
        metadata: Additional metadata about the detection
        timestamps: Optional timestamps for the data points
    """
    is_anomaly: np.ndarray
    scores: np.ndarray
    threshold: float
    method: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamps: Optional[np.ndarray] = None

    @property
    def anomaly_count(self) -> int:
        """Number of anomalies detected."""
        return int(np.sum(self.is_anomaly))

    @property
    def anomaly_rate(self) -> float:
        """Proportion of data points flagged as anomalies."""
        return self.anomaly_count / len(self.is_anomaly)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a pandas DataFrame."""
        df = pd.DataFrame({
            'is_anomaly': self.is_anomaly,
            'anomaly_score': self.scores,
            'threshold': self.threshold,
            'method': self.method
        })
        if self.timestamps is not None:
            df['timestamp'] = self.timestamps
        return df

    def get_anomaly_indices(self) -> np.ndarray:
        """Get indices of all anomalies."""
        return np.where(self.is_anomaly)[0]

    def summary(self) -> str:
        """Generate a summary string of the results."""
        return (
            f"Anomaly Detection Results ({self.method})\n"
            f"{'=' * 50}\n"
            f"Total samples: {len(self.is_anomaly)}\n"
            f"Anomalies detected: {self.anomaly_count}\n"
            f"Anomaly rate: {self.anomaly_rate:.2%}\n"
            f"Score range: [{self.scores.min():.4f}, {self.scores.max():.4f}]\n"
            f"Threshold: {self.threshold:.4f}"
        )


class BaseDetector(ABC):
    """
    Abstract base class for all anomaly detectors.

    All detector implementations should inherit from this class and
    implement the fit and predict methods.
    """

    def __init__(self, name: str = "BaseDetector"):
        self.name = name
        self.is_fitted = False
        self.feature_names: Optional[List[str]] = None

    @abstractmethod
    def fit(self, X: np.ndarray, **kwargs) -> 'BaseDetector':
        """
        Fit the detector to training data.

        Args:
            X: Training data of shape (n_samples, n_features)
            **kwargs: Additional fitting parameters

        Returns:
            self: The fitted detector
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray, **kwargs) -> AnomalyResult:
        """
        Predict anomalies in the data.

        Args:
            X: Data to analyze of shape (n_samples, n_features)
            **kwargs: Additional prediction parameters

        Returns:
            AnomalyResult containing detection results
        """
        pass

    def fit_predict(self, X: np.ndarray, **kwargs) -> AnomalyResult:
        """
        Fit the detector and predict anomalies in one step.

        Args:
            X: Data to fit and analyze
            **kwargs: Additional parameters

        Returns:
            AnomalyResult containing detection results
        """
        self.fit(X, **kwargs)
        return self.predict(X, **kwargs)

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        """Validate and convert input data to numpy array."""
        if isinstance(X, pd.DataFrame):
            if not self.is_fitted:
                self.feature_names = list(X.columns)
            X = X.values
        elif isinstance(X, list):
            X = np.array(X)

        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        if not isinstance(X, np.ndarray):
            raise TypeError(f"Expected numpy array, pandas DataFrame, or list, got {type(X)}")

        if X.shape[0] == 0:
            raise ValueError("Input data is empty")

        return X.astype(np.float64)

    def _check_fitted(self) -> None:
        """Check if the detector has been fitted."""
        if not self.is_fitted:
            raise RuntimeError(
                f"{self.name} has not been fitted. Call fit() before predict()."
            )

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance if available.

        Returns:
            Array of feature importance scores or None if not supported
        """
        return None

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return f"{self.name}({status})"
