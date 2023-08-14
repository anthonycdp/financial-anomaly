"""
Financial Anomaly Detection Library

A comprehensive library for detecting anomalies in financial transactions
using multiple methods including Isolation Forest, Autoencoders, and
Statistical approaches.
"""

from .base_detector import BaseDetector, AnomalyResult
from .isolation_forest_detector import IsolationForestDetector
from .autoencoder_detector import AutoencoderDetector
from .statistical_detector import StatisticalDetector
from .ensemble_detector import EnsembleDetector
from .preprocessor import DataPreprocessor
from .visualizer import AnomalyVisualizer

__version__ = "1.0.0"
__author__ = "Portfolio Project"

__all__ = [
    "BaseDetector",
    "AnomalyResult",
    "IsolationForestDetector",
    "AutoencoderDetector",
    "StatisticalDetector",
    "EnsembleDetector",
    "DataPreprocessor",
    "AnomalyVisualizer",
]
