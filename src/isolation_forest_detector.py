"""
Isolation Forest anomaly detector implementation.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any
from sklearn.ensemble import IsolationForest
from sklearn.tree import DecisionTreeClassifier

from .base_detector import BaseDetector, AnomalyResult


class IsolationForestDetector(BaseDetector):
    """
    Isolation Forest-based anomaly detector.

    Isolation Forest works by isolating observations through random feature
    selection and split values. Anomalies are easier to isolate and thus
    have shorter average path lengths in the trees.

    This implementation wraps scikit-learn's IsolationForest with additional
    functionality specific to financial anomaly detection.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.1,
        max_samples: str = "auto",
        max_features: float = 1.0,
        bootstrap: bool = False,
        n_jobs: int = -1,
        random_state: int = 42,
        feature_names: Optional[list] = None
    ):
        """
        Initialize the Isolation Forest detector.

        Args:
            n_estimators: Number of trees in the ensemble
            contamination: Expected proportion of anomalies in data
            max_samples: Number of samples to draw for each tree
            max_features: Proportion of features to consider for each tree
            bootstrap: Whether to sample with replacement
            n_jobs: Number of parallel jobs
            random_state: Random seed for reproducibility
            feature_names: Optional list of feature names
        """
        super().__init__(name="IsolationForest")

        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.feature_names = feature_names

        self.model = None
        self._feature_importance: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, **kwargs) -> 'IsolationForestDetector':
        """
        Fit the Isolation Forest model.

        Args:
            X: Training data of shape (n_samples, n_features)

        Returns:
            self: Fitted detector
        """
        X = self._validate_input(X)

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            n_jobs=self.n_jobs,
            random_state=self.random_state
        )

        self.model.fit(X)
        self.is_fitted = True

        # Compute feature importance using permutation method
        self._compute_feature_importance(X)

        return self

    def predict(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None,
        return_scores: bool = True,
        **kwargs
    ) -> AnomalyResult:
        """
        Predict anomalies in the data.

        Args:
            X: Data to analyze
            threshold: Optional custom threshold (default: use contamination-based)
            return_scores: Whether to include scores in results

        Returns:
            AnomalyResult with detection results
        """
        self._check_fitted()
        X = self._validate_input(X)

        # Get anomaly scores (lower = more anomalous in sklearn, so we negate)
        raw_scores = self.model.decision_function(X)
        scores = -raw_scores  # Convert to higher = more anomalous

        # Determine threshold
        if threshold is None:
            # Use the model's threshold based on contamination
            threshold = np.percentile(scores, (1 - self.contamination) * 100)

        is_anomaly = scores > threshold

        return AnomalyResult(
            is_anomaly=is_anomaly,
            scores=scores,
            threshold=threshold,
            method=self.name,
            metadata={
                'n_estimators': self.n_estimators,
                'contamination': self.contamination,
                'n_samples': X.shape[0],
                'n_features': X.shape[1]
            }
        )

    def _compute_feature_importance(self, X: np.ndarray) -> None:
        """
        Compute feature importance using a surrogate model approach.

        Uses the anomaly scores to train a decision tree and extract
        feature importance from it.
        """
        try:
            # Get anomaly scores
            scores = -self.model.decision_function(X)

            # Train a surrogate decision tree
            surrogate = DecisionTreeClassifier(
                max_depth=5,
                random_state=self.random_state
            )

            # Create binary labels based on median score
            labels = (scores > np.median(scores)).astype(int)
            surrogate.fit(X, labels)

            self._feature_importance = surrogate.feature_importances_
        except Exception:
            self._feature_importance = None

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores.

        Returns:
            Array of importance scores for each feature
        """
        return self._feature_importance

    def get_feature_importance_df(self, feature_names: Optional[list] = None) -> pd.DataFrame:
        """
        Get feature importance as a sorted DataFrame.

        Args:
            feature_names: Optional feature names (uses self.feature_names if not provided)

        Returns:
            DataFrame with features and their importance scores
        """
        importance = self.get_feature_importance()
        if importance is None:
            raise ValueError("Feature importance not available. Fit the model first.")

        names = feature_names or self.feature_names
        if names is None:
            names = [f"feature_{i}" for i in range(len(importance))]

        df = pd.DataFrame({
            'feature': names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        return df.reset_index(drop=True)

    def optimize_contamination(
        self,
        X: np.ndarray,
        known_anomaly_rate: Optional[float] = None,
        method: str = "auto"
    ) -> float:
        """
        Optimize the contamination parameter.

        Args:
            X: Validation data
            known_anomaly_rate: If known, the true anomaly rate
            method: Optimization method ('auto', 'elbow', 'percentile')

        Returns:
            Optimized contamination value
        """
        X = self._validate_input(X)

        if method == "auto" and known_anomaly_rate is not None:
            return known_anomaly_rate

        # Use elbow method on score distribution
        scores = -self.model.decision_function(X)
        sorted_scores = np.sort(scores)[::-1]

        # Find elbow point
        n_points = len(sorted_scores)
        all_coords = np.vstack((range(n_points), sorted_scores)).T

        # Vector from first to last point
        line_vec = all_coords[-1] - all_coords[0]
        line_vec_norm = line_vec / np.linalg.norm(line_vec)

        # Distance from each point to the line
        vec_from_first = all_coords - all_coords[0]
        scalar_prod = np.sum(vec_from_first * line_vec_norm, axis=1)
        vec_from_first_parallel = np.outer(scalar_prod, line_vec_norm)
        vec_to_line = vec_from_first - vec_from_first_parallel
        dist_to_line = np.linalg.norm(vec_to_line, axis=1)

        elbow_idx = np.argmax(dist_to_line)
        return (elbow_idx + 1) / n_points

    def set_params(self, **params) -> 'IsolationForestDetector':
        """
        Set parameters of the detector.

        Args:
            **params: Parameters to set

        Returns:
            self
        """
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                raise ValueError(f"Unknown parameter: {param}")

        # Reset model to apply new parameters
        self.model = None
        self.is_fitted = False

        return self

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return (
            f"IsolationForestDetector("
            f"n_estimators={self.n_estimators}, "
            f"contamination={self.contamination}, "
            f"status={status})"
        )
