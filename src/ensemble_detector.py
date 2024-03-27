"""
Ensemble anomaly detector that combines multiple detection methods.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass

from .base_detector import BaseDetector, AnomalyResult
from .isolation_forest_detector import IsolationForestDetector
from .autoencoder_detector import AutoencoderDetector
from .statistical_detector import StatisticalDetector
from .utils import EPSILON


@dataclass
class EnsembleConfig:
    """Configuration for ensemble detector."""
    use_isolation_forest: bool = True
    use_autoencoder: bool = True
    use_statistical: bool = True
    statistical_method: str = "zscore"
    contamination: float = 0.1
    voting: str = "soft"  # 'soft' or 'hard'
    weights: Optional[Dict[str, float]] = None
    threshold_method: str = "majority"  # 'majority', 'unanimous', 'weighted', 'any'


class EnsembleDetector(BaseDetector):
    """
    Ensemble detector combining multiple anomaly detection methods.

    Combines predictions from Isolation Forest, Autoencoder, and Statistical
    methods using various voting strategies for more robust detection.
    """

    def __init__(
        self,
        detectors: Optional[List[BaseDetector]] = None,
        config: Optional[EnsembleConfig] = None,
        voting: str = "soft",
        weights: Optional[Dict[str, float]] = None,
        contamination: float = 0.1,
        threshold_method: str = "majority"
    ):
        """
        Initialize the Ensemble detector.

        Args:
            detectors: List of detector instances (if None, creates default set)
            config: Configuration for default detectors
            voting: Voting strategy ('soft' for weighted average, 'hard' for majority)
            weights: Dictionary of detector weights {detector_name: weight}
            contamination: Expected anomaly proportion
            threshold_method: How to determine ensemble threshold
        """
        super().__init__(name="EnsembleDetector")

        self.config = config or EnsembleConfig()
        self.voting = voting
        self.weights = weights or {}
        self.contamination = contamination
        self.threshold_method = threshold_method

        # Initialize detectors
        if detectors is not None:
            self.detectors = detectors
        else:
            self.detectors = self._create_default_detectors()

        self._detector_results: Dict[str, AnomalyResult] = {}
        self._combined_scores: Optional[np.ndarray] = None

    def _create_default_detectors(self) -> List[BaseDetector]:
        """Create the default set of detectors."""
        detectors = []

        if self.config.use_isolation_forest:
            detectors.append(IsolationForestDetector(
                contamination=self.contamination,
                n_estimators=100,
                random_state=42
            ))

        if self.config.use_autoencoder:
            detectors.append(AutoencoderDetector(
                contamination=self.contamination,
                encoding_dim=8,
                epochs=50
            ))

        if self.config.use_statistical:
            detectors.append(StatisticalDetector(
                method=self.config.statistical_method,
                contamination=self.contamination
            ))

        return detectors

    def add_detector(self, detector: BaseDetector) -> 'EnsembleDetector':
        """
        Add a detector to the ensemble.

        Args:
            detector: Detector instance to add

        Returns:
            self
        """
        self.detectors.append(detector)
        return self

    def fit(self, X: np.ndarray, **kwargs) -> 'EnsembleDetector':
        """
        Fit all detectors in the ensemble.

        Args:
            X: Training data

        Returns:
            self: Fitted detector
        """
        X = self._validate_input(X)

        for detector in self.detectors:
            detector.fit(X, **kwargs)

        self.is_fitted = True
        return self

    def predict(
        self,
        X: np.ndarray,
        return_all: bool = False,
        **kwargs
    ) -> Union[AnomalyResult, tuple]:
        """
        Predict anomalies using ensemble voting.

        Args:
            X: Data to analyze
            return_all: Whether to return individual detector results

        Returns:
            AnomalyResult (and optionally individual results)
        """
        self._check_fitted()
        X = self._validate_input(X)

        # Get predictions from all detectors
        self._detector_results = {}
        all_scores = []

        for detector in self.detectors:
            result = detector.predict(X)
            self._detector_results[detector.name] = result
            all_scores.append(result.scores)

        # Normalize scores for fair comparison
        normalized_scores = self._normalize_scores(all_scores)

        # Combine scores based on voting strategy
        if self.voting == "soft":
            combined_scores = self._soft_vote(normalized_scores)
        else:
            combined_scores = self._hard_vote(normalized_scores)

        self._combined_scores = combined_scores

        # Determine ensemble threshold
        threshold = self._compute_ensemble_threshold(combined_scores)

        # Final prediction
        is_anomaly = combined_scores > threshold

        result = AnomalyResult(
            is_anomaly=is_anomaly,
            scores=combined_scores,
            threshold=threshold,
            method=self.name,
            metadata={
                'voting': self.voting,
                'threshold_method': self.threshold_method,
                'n_detectors': len(self.detectors),
                'detector_names': [d.name for d in self.detectors]
            }
        )

        if return_all:
            return result, self._detector_results
        return result

    def _normalize_scores(self, scores_list: List[np.ndarray]) -> List[np.ndarray]:
        """Normalize scores to [0, 1] range for fair combination."""
        normalized = []
        for scores in scores_list:
            min_s, max_s = scores.min(), scores.max()
            if max_s - min_s > EPSILON:
                norm = (scores - min_s) / (max_s - min_s)
            else:
                norm = np.zeros_like(scores)
            normalized.append(norm)
        return normalized

    def _soft_vote(self, normalized_scores: List[np.ndarray]) -> np.ndarray:
        """Combine scores using weighted average."""
        if not self.weights:
            # Equal weights
            weights = np.ones(len(normalized_scores)) / len(normalized_scores)
        else:
            # Use provided weights
            weights = np.array([
                self.weights.get(d.name, 1.0)
                for d in self.detectors
            ])
            weights = weights / weights.sum()

        combined = np.zeros(len(normalized_scores[0]))
        for i, scores in enumerate(normalized_scores):
            combined += weights[i] * scores

        return combined

    def _hard_vote(self, normalized_scores: List[np.ndarray]) -> np.ndarray:
        """Combine scores using majority voting on binary predictions."""
        # First, get binary predictions from each detector
        binary_predictions = []
        for i, (detector, scores) in enumerate(zip(self.detectors, normalized_scores)):
            result = self._detector_results[detector.name]
            binary_predictions.append(result.is_anomaly.astype(float))

        # Average of binary predictions (fraction of detectors agreeing)
        return np.mean(binary_predictions, axis=0)

    def _compute_ensemble_threshold(self, scores: np.ndarray) -> float:
        """Compute threshold for ensemble prediction."""
        if self.threshold_method == "majority":
            # Anomaly if more than half of detectors agree
            return 0.5
        elif self.threshold_method == "unanimous":
            # Anomaly only if all detectors agree
            return 1.0
        elif self.threshold_method == "any":
            # Anomaly if any detector flags it
            return 0.0
        elif self.threshold_method == "weighted":
            # Use contamination-based percentile
            return np.percentile(scores, (1 - self.contamination) * 100)
        else:
            # Default to percentile
            return np.percentile(scores, (1 - self.contamination) * 100)

    def get_detector_agreement(self) -> np.ndarray:
        """
        Get agreement level between detectors for each sample.

        Returns:
            Array of agreement scores (0 = no agreement, 1 = full agreement)
        """
        if not self._detector_results:
            raise RuntimeError("No predictions made yet. Call predict() first.")

        predictions = np.array([
            result.is_anomaly.astype(float)
            for result in self._detector_results.values()
        ])

        # Agreement = 1 - variance of predictions
        return 1 - np.var(predictions, axis=0)

    def get_detector_contributions(
        self,
        sample_idx: int
    ) -> Dict[str, float]:
        """
        Get each detector's contribution for a specific sample.

        Args:
            sample_idx: Index of the sample

        Returns:
            Dictionary of detector name -> contribution score
        """
        if not self._detector_results:
            raise RuntimeError("No predictions made yet. Call predict() first.")

        contributions = {}
        for name, result in self._detector_results.items():
            contributions[name] = result.scores[sample_idx]

        return contributions

    def get_disagreement_samples(self) -> np.ndarray:
        """
        Get indices of samples where detectors disagree most.

        Returns:
            Array of sample indices sorted by disagreement level
        """
        agreement = self.get_detector_agreement()
        # Sort by agreement (ascending), so most disagreed come first
        return np.argsort(agreement)

    def summary(self) -> pd.DataFrame:
        """
        Get a summary of detector performance.

        Returns:
            DataFrame with detector metrics
        """
        if not self._detector_results:
            raise RuntimeError("No predictions made yet. Call predict() first.")

        summary_data = []
        for name, result in self._detector_results.items():
            summary_data.append({
                'detector': name,
                'anomaly_count': result.anomaly_count,
                'anomaly_rate': result.anomaly_rate,
                'score_mean': np.mean(result.scores),
                'score_std': np.std(result.scores),
                'threshold': result.threshold
            })

        return pd.DataFrame(summary_data)

    def set_weights(self, weights: Dict[str, float]) -> 'EnsembleDetector':
        """
        Set weights for each detector.

        Args:
            weights: Dictionary of detector name -> weight

        Returns:
            self
        """
        self.weights = weights
        return self

    def optimize_weights(
        self,
        X: np.ndarray,
        y: np.ndarray,
        method: str = "grid"
    ) -> Dict[str, float]:
        """
        Optimize detector weights using labeled data.

        Args:
            X: Validation data
            y: True labels (1 for anomaly, 0 for normal)
            method: Optimization method

        Returns:
            Optimized weights dictionary
        """
        # Get predictions from all detectors
        scores_dict = {}
        for detector in self.detectors:
            result = detector.predict(X)
            scores_dict[detector.name] = result.scores

        if method == "grid":
            # Simple grid search over weight combinations
            best_weights = {}
            best_f1 = 0

            weight_options = [0.2, 0.4, 0.6, 0.8, 1.0]

            from itertools import product

            for combo in product(weight_options, repeat=len(self.detectors)):
                weights = {d.name: w for d, w in zip(self.detectors, combo)}

                # Compute combined score
                combined = np.zeros(len(X))
                total_weight = sum(weights.values())
                for name, scores in scores_dict.items():
                    combined += weights[name] * scores / total_weight

                # Evaluate
                threshold = np.percentile(combined, (1 - y.mean()) * 100)
                preds = (combined > threshold).astype(int)

                # F1 score
                tp = np.sum((preds == 1) & (y == 1))
                fp = np.sum((preds == 1) & (y == 0))
                fn = np.sum((preds == 0) & (y == 1))

                precision = tp / (tp + fp + EPSILON)
                recall = tp / (tp + fn + EPSILON)
                f1 = 2 * precision * recall / (precision + recall + EPSILON)

                if f1 > best_f1:
                    best_f1 = f1
                    best_weights = weights.copy()

            self.weights = best_weights
            return best_weights

        else:
            # Default to equal weights
            self.weights = {d.name: 1.0 for d in self.detectors}
            return self.weights

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        detectors_str = ", ".join([d.name for d in self.detectors])
        return (
            f"EnsembleDetector("
            f"detectors=[{detectors_str}], "
            f"voting={self.voting}, "
            f"status={status})"
        )
