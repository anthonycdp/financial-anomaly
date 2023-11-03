"""
Statistical anomaly detector implementation.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Tuple
from scipy import stats
import warnings

from .base_detector import BaseDetector, AnomalyResult
from .utils import EPSILON


class StatisticalDetector(BaseDetector):
    """
    Statistical methods for anomaly detection.

    Implements multiple statistical approaches:
    - Z-Score: Detects values that deviate significantly from the mean
    - IQR: Interquartile Range based detection
    - MAD: Median Absolute Deviation (robust to outliers)
    - Moving Average: Time-series based detection
    - Percentile: Simple percentile-based thresholds
    """

    def __init__(
        self,
        method: str = "zscore",
        threshold: float = 3.0,
        window_size: int = 30,
        min_periods: int = 5,
        contamination: float = 0.1,
        two_sided: bool = True,
        adaptive: bool = False,
        adaptive_rate: float = 0.1
    ):
        """
        Initialize the Statistical detector.

        Args:
            method: Detection method ('zscore', 'iqr', 'mad', 'moving_average', 'percentile')
            threshold: Threshold for anomaly detection (meaning varies by method)
            window_size: Window size for moving average method
            min_periods: Minimum periods required for calculation
            contamination: Expected proportion of anomalies (for percentile method)
            two_sided: Whether to detect anomalies in both directions
            adaptive: Whether to use adaptive thresholds
            adaptive_rate: Learning rate for adaptive thresholds
        """
        super().__init__(name=f"Statistical_{method}")

        self.method = method.lower()
        self.threshold = threshold
        self.window_size = window_size
        self.min_periods = min_periods
        self.contamination = contamination
        self.two_sided = two_sided
        self.adaptive = adaptive
        self.adaptive_rate = adaptive_rate

        # Fitted parameters
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._median: Optional[np.ndarray] = None
        self._mad: Optional[np.ndarray] = None
        self._q1: Optional[np.ndarray] = None
        self._q3: Optional[np.ndarray] = None
        self._iqr: Optional[np.ndarray] = None
        self._percentiles: Optional[Dict[str, np.ndarray]] = None

        # For adaptive methods
        self._adaptive_params: Dict[str, Any] = {}

    def fit(self, X: np.ndarray, **kwargs) -> 'StatisticalDetector':
        """
        Fit the statistical detector.

        Args:
            X: Training data

        Returns:
            self: Fitted detector
        """
        X = self._validate_input(X)

        if self.method == "zscore":
            self._fit_zscore(X)
        elif self.method == "iqr":
            self._fit_iqr(X)
        elif self.method == "mad":
            self._fit_mad(X)
        elif self.method == "percentile":
            self._fit_percentile(X)
        elif self.method == "moving_average":
            self._fit_moving_average(X)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        self.is_fitted = True
        return self

    def _fit_zscore(self, X: np.ndarray) -> None:
        """Fit Z-score parameters."""
        self._mean = np.mean(X, axis=0)
        self._std = np.std(X, axis=0)
        self._std[self._std == 0] = EPSILON

    def _fit_iqr(self, X: np.ndarray) -> None:
        """Fit IQR parameters."""
        self._q1 = np.percentile(X, 25, axis=0)
        self._q3 = np.percentile(X, 75, axis=0)
        self._iqr = self._q3 - self._q1
        self._iqr[self._iqr == 0] = EPSILON

    def _fit_mad(self, X: np.ndarray) -> None:
        """Fit MAD parameters."""
        self._median = np.median(X, axis=0)
        self._mad = np.median(np.abs(X - self._median), axis=0)
        self._mad[self._mad == 0] = EPSILON

    def _fit_percentile(self, X: np.ndarray) -> None:
        """Fit percentile parameters."""
        lower_pct = self.contamination / 2 * 100
        upper_pct = (1 - self.contamination / 2) * 100

        self._percentiles = {
            'lower': np.percentile(X, lower_pct, axis=0),
            'upper': np.percentile(X, upper_pct, axis=0)
        }

    def _fit_moving_average(self, X: np.ndarray) -> None:
        """Initialize moving average parameters."""
        self._mean = np.mean(X, axis=0)
        self._std = np.std(X, axis=0)
        self._std[self._std == 0] = EPSILON

        if self.adaptive:
            self._adaptive_params['mean'] = self._mean.copy()
            self._adaptive_params['std'] = self._std.copy()

    def predict(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None,
        **kwargs
    ) -> AnomalyResult:
        """
        Predict anomalies using statistical methods.

        Args:
            X: Data to analyze
            threshold: Optional custom threshold

        Returns:
            AnomalyResult with detection results
        """
        self._check_fitted()
        X = self._validate_input(X)

        if threshold is None:
            threshold = self.threshold

        if self.method == "zscore":
            scores, is_anomaly = self._predict_zscore(X, threshold)
        elif self.method == "iqr":
            scores, is_anomaly = self._predict_iqr(X, threshold)
        elif self.method == "mad":
            scores, is_anomaly = self._predict_mad(X, threshold)
        elif self.method == "percentile":
            scores, is_anomaly = self._predict_percentile(X)
        elif self.method == "moving_average":
            scores, is_anomaly = self._predict_moving_average(X, threshold)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return AnomalyResult(
            is_anomaly=is_anomaly,
            scores=scores,
            threshold=threshold,
            method=self.name,
            metadata={
                'method': self.method,
                'threshold': threshold,
                'n_samples': X.shape[0],
                'n_features': X.shape[1],
                'two_sided': self.two_sided
            }
        )

    def _predict_zscore(
        self,
        X: np.ndarray,
        threshold: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using Z-score."""
        # Compute z-scores
        z_scores = np.abs((X - self._mean) / self._std)

        # Aggregate scores across features (max or mean)
        scores = np.max(z_scores, axis=1)

        is_anomaly = scores > threshold

        return scores, is_anomaly

    def _predict_iqr(
        self,
        X: np.ndarray,
        threshold: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using IQR method."""
        # Compute deviation from IQR bounds
        lower_bound = self._q1 - threshold * self._iqr
        upper_bound = self._q3 + threshold * self._iqr

        # Compute scores as max deviation from bounds
        lower_deviation = np.maximum(0, lower_bound - X)
        upper_deviation = np.maximum(0, X - upper_bound)

        # Normalize by IQR for scoring
        deviation = np.maximum(lower_deviation, upper_deviation) / self._iqr
        scores = np.max(deviation, axis=1)

        # Check if outside bounds
        is_lower_anomaly = np.any(X < lower_bound, axis=1)
        is_upper_anomaly = np.any(X > upper_bound, axis=1)
        is_anomaly = is_lower_anomaly | is_upper_anomaly

        return scores, is_anomaly

    def _predict_mad(
        self,
        X: np.ndarray,
        threshold: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using Median Absolute Deviation."""
        # Compute modified z-scores using MAD
        # Scale factor for normal distribution: 0.6745 is the 0.75th quantile
        modified_z = 0.6745 * np.abs(X - self._median) / self._mad

        scores = np.max(modified_z, axis=1)
        is_anomaly = scores > threshold

        return scores, is_anomaly

    def _predict_percentile(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using percentile bounds."""
        lower = self._percentiles['lower']
        upper = self._percentiles['upper']

        lower_deviation = np.maximum(0, lower - X) / (np.abs(lower) + EPSILON)
        upper_deviation = np.maximum(0, X - upper) / (np.abs(upper) + EPSILON)

        scores = np.max(np.maximum(lower_deviation, upper_deviation), axis=1)

        is_lower_anomaly = np.any(X < lower, axis=1)
        is_upper_anomaly = np.any(X > upper, axis=1)
        is_anomaly = is_lower_anomaly | is_upper_anomaly

        return scores, is_anomaly

    def _predict_moving_average(
        self,
        X: np.ndarray,
        threshold: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomalies using moving average."""
        n_samples, n_features = X.shape

        # Use adaptive or static parameters
        mean = self._adaptive_params.get('mean', self._mean)
        std = self._adaptive_params.get('std', self._std)

        scores = np.zeros(n_samples)
        is_anomaly = np.zeros(n_samples, dtype=bool)

        # Compute scores with rolling statistics
        for i in range(n_samples):
            # Z-score for this sample
            z_score = np.max(np.abs((X[i] - mean) / std))
            scores[i] = z_score
            is_anomaly[i] = z_score > threshold

            # Update adaptive parameters if enabled
            if self.adaptive and not is_anomaly[i]:
                # Exponential moving average update
                self._adaptive_params['mean'] = (
                    (1 - self.adaptive_rate) * mean +
                    self.adaptive_rate * X[i]
                )
                # Update std using Welford's algorithm approximation
                delta = X[i] - self._adaptive_params['mean']
                self._adaptive_params['std'] = np.sqrt(
                    (1 - self.adaptive_rate) * std**2 +
                    self.adaptive_rate * delta**2
                )
                mean = self._adaptive_params['mean']
                std = self._adaptive_params['std']

        return scores, is_anomaly

    def detect_point_anomalies(
        self,
        X: np.ndarray,
        feature_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Detect point anomalies in specific features.

        Args:
            X: Data to analyze
            feature_idx: Specific feature index (None for all)

        Returns:
            Boolean array of anomalies
        """
        self._check_fitted()
        X = self._validate_input(X)

        if feature_idx is not None:
            X = X[:, feature_idx:feature_idx+1]

        result = self.predict(X)
        return result.is_anomaly

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get the fitted statistical parameters.

        Returns:
            Dictionary of fitted parameters
        """
        stats_dict = {
            'method': self.method,
            'is_fitted': self.is_fitted
        }

        if self._mean is not None:
            stats_dict['mean'] = self._mean
        if self._std is not None:
            stats_dict['std'] = self._std
        if self._median is not None:
            stats_dict['median'] = self._median
        if self._mad is not None:
            stats_dict['mad'] = self._mad
        if self._q1 is not None:
            stats_dict['q1'] = self._q1
        if self._q3 is not None:
            stats_dict['q3'] = self._q3
        if self._iqr is not None:
            stats_dict['iqr'] = self._iqr
        if self._percentiles is not None:
            stats_dict['percentiles'] = self._percentiles

        return stats_dict

    @staticmethod
    def compare_methods(
        X: np.ndarray,
        methods: List[str] = None,
        thresholds: Dict[str, float] = None
    ) -> pd.DataFrame:
        """
        Compare different statistical methods on the same data.

        Args:
            X: Input data
            methods: List of methods to compare
            thresholds: Dict of method -> threshold

        Returns:
            DataFrame with comparison results
        """
        if methods is None:
            methods = ['zscore', 'iqr', 'mad', 'percentile']

        if thresholds is None:
            thresholds = {
                'zscore': 3.0,
                'iqr': 1.5,
                'mad': 3.5,
                'percentile': 0.95
            }

        results = []
        for method in methods:
            detector = StatisticalDetector(
                method=method,
                threshold=thresholds.get(method, 3.0)
            )
            detector.fit(X)
            result = detector.predict(X)

            results.append({
                'method': method,
                'anomaly_count': result.anomaly_count,
                'anomaly_rate': result.anomaly_rate,
                'score_mean': np.mean(result.scores),
                'score_std': np.std(result.scores)
            })

        return pd.DataFrame(results)

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return (
            f"StatisticalDetector("
            f"method={self.method}, "
            f"threshold={self.threshold}, "
            f"status={status})"
        )
