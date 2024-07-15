"""
Visualization utilities for anomaly detection results.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Union, Tuple
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import warnings

from .base_detector import AnomalyResult
from .utils import EPSILON


class AnomalyVisualizer:
    """
    Comprehensive visualization tools for anomaly detection results.

    Provides static visualizations for:
    - Time series with anomaly highlights
    - Score distributions
    - Feature analysis
    - Detector comparisons
    - Reconstruction error plots
    """

    def __init__(
        self,
        figsize: Tuple[int, int] = (12, 6),
        style: str = "seaborn-v0_8-whitegrid",
        anomaly_color: str = "red",
        normal_color: str = "blue",
        threshold_color: str = "orange"
    ):
        """
        Initialize the visualizer.

        Args:
            figsize: Default figure size
            style: Matplotlib style
            anomaly_color: Color for anomaly points
            normal_color: Color for normal points
            threshold_color: Color for threshold lines
        """
        self.figsize = figsize
        self.anomaly_color = anomaly_color
        self.normal_color = normal_color
        self.threshold_color = threshold_color

        # Set style
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("seaborn-v0_8-whitegrid")

    def plot_time_series(
        self,
        data: np.ndarray,
        result: AnomalyResult,
        timestamps: Optional[np.ndarray] = None,
        feature_idx: int = 0,
        title: str = "Time Series with Anomalies",
        show_threshold: bool = True,
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """
        Plot time series data with anomaly highlights.

        Args:
            data: Original data array
            result: AnomalyResult from detector
            timestamps: Optional timestamp array
            feature_idx: Which feature to plot for multivariate data
            title: Plot title
            show_threshold: Whether to show threshold line
            ax: Existing axes to plot on

        Returns:
            matplotlib Figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure

        # Get data to plot
        if len(data.shape) > 1:
            y = data[:, feature_idx]
        else:
            y = data

        x = timestamps if timestamps is not None else np.arange(len(y))

        # Plot normal points
        normal_mask = ~result.is_anomaly
        ax.scatter(
            x[normal_mask], y[normal_mask],
            c=self.normal_color, alpha=0.5, s=20, label='Normal'
        )

        # Plot anomalies
        ax.scatter(
            x[result.is_anomaly], y[result.is_anomaly],
            c=self.anomaly_color, s=50, marker='x', label='Anomaly'
        )

        # Add threshold line
        if show_threshold and result.threshold is not None:
            ax.axhline(
                y=result.threshold, color=self.threshold_color,
                linestyle='--', label=f'Threshold ({result.threshold:.3f})'
            )

        ax.set_xlabel('Time' if timestamps is not None else 'Index')
        ax.set_ylabel('Value')
        ax.set_title(title)
        ax.legend()

        if timestamps is not None and hasattr(timestamps[0], 'strftime'):
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.xticks(rotation=45)

        plt.tight_layout()
        return fig

    def plot_scores(
        self,
        result: AnomalyResult,
        title: str = "Anomaly Score Distribution",
        bins: int = 50,
        show_threshold: bool = True,
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """
        Plot the distribution of anomaly scores.

        Args:
            result: AnomalyResult from detector
            title: Plot title
            bins: Number of histogram bins
            show_threshold: Whether to show threshold line
            ax: Existing axes to plot on

        Returns:
            matplotlib Figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure

        # Histogram of scores
        ax.hist(
            result.scores[~result.is_anomaly],
            bins=bins, alpha=0.7, color=self.normal_color,
            label='Normal'
        )
        ax.hist(
            result.scores[result.is_anomaly],
            bins=bins, alpha=0.7, color=self.anomaly_color,
            label='Anomaly'
        )

        # Add threshold line
        if show_threshold and result.threshold is not None:
            ax.axvline(
                x=result.threshold, color=self.threshold_color,
                linestyle='--', linewidth=2,
                label=f'Threshold ({result.threshold:.3f})'
            )

        ax.set_xlabel('Anomaly Score')
        ax.set_ylabel('Frequency')
        ax.set_title(title)
        ax.legend()

        plt.tight_layout()
        return fig

    def plot_feature_contribution(
        self,
        data: np.ndarray,
        result: AnomalyResult,
        feature_names: Optional[List[str]] = None,
        top_n: int = 10,
        title: str = "Feature Contribution to Anomalies",
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """
        Plot feature contribution to anomalies.

        Args:
            data: Original data array
            result: AnomalyResult from detector
            feature_names: Names of features
            top_n: Number of top features to show
            title: Plot title
            ax: Existing axes to plot on

        Returns:
            matplotlib Figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure

        n_features = data.shape[1] if len(data.shape) > 1 else 1

        if feature_names is None:
            feature_names = [f"Feature {i}" for i in range(n_features)]

        # Compute anomaly score contribution per feature
        anomaly_data = data[result.is_anomaly]
        normal_data = data[~result.is_anomaly]

        # Z-score of anomaly data relative to normal distribution
        normal_mean = np.mean(normal_data, axis=0)
        normal_std = np.std(normal_data, axis=0)
        normal_std[normal_std == 0] = EPSILON

        anomaly_zscores = np.mean(np.abs(anomaly_data - normal_mean) / normal_std, axis=0)

        # Sort by contribution
        sorted_idx = np.argsort(anomaly_zscores)[::-1][:top_n]

        # Plot
        ax.barh(
            [feature_names[i] for i in sorted_idx],
            anomaly_zscores[sorted_idx],
            color=self.anomaly_color,
            alpha=0.7
        )

        ax.set_xlabel('Average Z-Score Deviation')
        ax.set_title(title)
        ax.invert_yaxis()

        plt.tight_layout()
        return fig

    def plot_reconstruction_error(
        self,
        original: np.ndarray,
        reconstructed: np.ndarray,
        result: AnomalyResult,
        title: str = "Reconstruction Error Analysis",
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """
        Plot reconstruction error for autoencoder-based detection.

        Args:
            original: Original data
            reconstructed: Reconstructed data
            result: AnomalyResult from detector
            title: Plot title
            ax: Existing axes to plot on

        Returns:
            matplotlib Figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure

        # Compute reconstruction error per sample
        errors = np.mean((original - reconstructed) ** 2, axis=1)

        # Sort for visualization
        sorted_idx = np.argsort(errors)
        sorted_errors = errors[sorted_idx]
        sorted_anomaly = result.is_anomaly[sorted_idx]

        # Plot
        x = np.arange(len(errors))
        colors = np.where(sorted_anomaly, self.anomaly_color, self.normal_color)

        ax.scatter(x, sorted_errors, c=colors, alpha=0.6, s=10)

        if result.threshold is not None:
            ax.axhline(
                y=result.threshold, color=self.threshold_color,
                linestyle='--', label=f'Threshold ({result.threshold:.3f})'
            )

        ax.set_xlabel('Sample (sorted by error)')
        ax.set_ylabel('Reconstruction Error')
        ax.set_title(title)

        legend_elements = [
            Patch(facecolor=self.normal_color, label='Normal'),
            Patch(facecolor=self.anomaly_color, label='Anomaly')
        ]
        ax.legend(handles=legend_elements)

        plt.tight_layout()
        return fig

    def plot_detector_comparison(
        self,
        results: Dict[str, AnomalyResult],
        title: str = "Detector Comparison",
        metric: str = "anomaly_rate"
    ) -> plt.Figure:
        """
        Compare results from multiple detectors.

        Args:
            results: Dictionary of detector name -> AnomalyResult
            title: Plot title
            metric: Metric to compare ('anomaly_rate', 'score_mean', 'score_std')

        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        names = list(results.keys())
        values = []

        for name, result in results.items():
            if metric == "anomaly_rate":
                values.append(result.anomaly_rate)
            elif metric == "score_mean":
                values.append(np.mean(result.scores))
            elif metric == "score_std":
                values.append(np.std(result.scores))
            else:
                values.append(result.anomaly_rate)

        colors = [self.normal_color if v < 0.1 else self.anomaly_color for v in values]

        bars = ax.bar(names, values, color=colors, alpha=0.7)

        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(title)
        plt.xticks(rotation=45, ha='right')

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.3f}', ha='center', va='bottom'
            )

        plt.tight_layout()
        return fig

    def plot_confusion_matrix(
        self,
        result: AnomalyResult,
        y_true: np.ndarray,
        labels: List[str] = None,
        title: str = "Confusion Matrix",
        normalize: bool = False
    ) -> plt.Figure:
        """
        Plot confusion matrix for labeled data.

        Args:
            result: AnomalyResult from detector
            y_true: True labels (1 for anomaly, 0 for normal)
            labels: Labels for display
            title: Plot title
            normalize: Whether to normalize values

        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        # Compute confusion matrix
        y_pred = result.is_anomaly.astype(int)

        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        cm = np.array([[tn, fp], [fn, tp]])

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

        if labels is None:
            labels = ['Normal', 'Anomaly']

        # Plot
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)

        ax.set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=labels, yticklabels=labels,
               title=title,
               ylabel='True label',
               xlabel='Predicted label')

        # Add text annotations
        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i in range(2):
            for j in range(2):
                ax.text(j, i, format(cm[i, j], fmt),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black")

        plt.tight_layout()
        return fig

    def plot_roc_curve(
        self,
        results: Dict[str, AnomalyResult],
        y_true: np.ndarray,
        title: str = "ROC Curve Comparison"
    ) -> plt.Figure:
        """
        Plot ROC curves for multiple detectors.

        Args:
            results: Dictionary of detector name -> AnomalyResult
            y_true: True labels
            title: Plot title

        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        for name, result in results.items():
            # Compute ROC curve
            scores = result.scores
            fpr, tpr, auc = self._compute_roc(scores, y_true)

            ax.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')

        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(title)
        ax.legend(loc='lower right')

        plt.tight_layout()
        return fig

    def _compute_roc(
        self,
        scores: np.ndarray,
        y_true: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute ROC curve points and AUC."""
        # Sort by score
        sorted_idx = np.argsort(scores)[::-1]
        scores_sorted = scores[sorted_idx]
        y_sorted = y_true[sorted_idx]

        # Compute TPR and FPR at each threshold
        tpr_list = [0.0]
        fpr_list = [0.0]

        n_pos = np.sum(y_true == 1)
        n_neg = np.sum(y_true == 0)

        tp = 0
        fp = 0

        for i, y in enumerate(y_sorted):
            if y == 1:
                tp += 1
            else:
                fp += 1

            tpr_list.append(tp / n_pos if n_pos > 0 else 0)
            fpr_list.append(fp / n_neg if n_neg > 0 else 0)

        fpr = np.array(fpr_list)
        tpr = np.array(tpr_list)

        # Compute AUC using trapezoidal rule
        auc = np.trapz(tpr, fpr)

        return fpr, tpr, auc

    def plot_latent_space(
        self,
        latent: np.ndarray,
        result: AnomalyResult,
        title: str = "Latent Space Visualization",
        method: str = "pca"
    ) -> plt.Figure:
        """
        Plot latent space representation of data.

        Args:
            latent: Latent representations
            result: AnomalyResult for coloring
            title: Plot title
            method: Dimensionality reduction method ('pca' or 'tsne')

        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Reduce to 2D if needed
        if latent.shape[1] > 2:
            if method == "pca":
                from sklearn.decomposition import PCA
                reducer = PCA(n_components=2)
            else:
                from sklearn.manifold import TSNE
                reducer = TSNE(n_components=2, random_state=42)

            latent_2d = reducer.fit_transform(latent)
        else:
            latent_2d = latent

        # Plot
        ax.scatter(
            latent_2d[~result.is_anomaly, 0],
            latent_2d[~result.is_anomaly, 1],
            c=self.normal_color, alpha=0.5, s=20, label='Normal'
        )
        ax.scatter(
            latent_2d[result.is_anomaly, 0],
            latent_2d[result.is_anomaly, 1],
            c=self.anomaly_color, alpha=0.7, s=50, marker='x', label='Anomaly'
        )

        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_title(title)
        ax.legend()

        plt.tight_layout()
        return fig

    def create_dashboard(
        self,
        data: np.ndarray,
        result: AnomalyResult,
        y_true: Optional[np.ndarray] = None,
        reconstructed: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        title: str = "Anomaly Detection Dashboard"
    ) -> plt.Figure:
        """
        Create a comprehensive dashboard with multiple visualizations.

        Args:
            data: Original data
            result: AnomalyResult from detector
            y_true: Optional true labels
            reconstructed: Optional reconstructed data
            feature_names: Optional feature names
            title: Dashboard title

        Returns:
            matplotlib Figure with subplots
        """
        n_plots = 3 + (1 if y_true is not None else 0) + (1 if reconstructed is not None else 0)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()

        # Time series plot
        self.plot_time_series(
            data, result, title="Time Series",
            ax=axes[0]
        )

        # Score distribution
        self.plot_scores(
            result, title="Score Distribution",
            ax=axes[1]
        )

        # Feature contribution
        self.plot_feature_contribution(
            data, result, feature_names=feature_names,
            title="Feature Contribution", ax=axes[2]
        )

        plot_idx = 3

        # Confusion matrix if labels provided
        if y_true is not None:
            self.plot_confusion_matrix(
                result, y_true, title="Confusion Matrix",
                ax=axes[plot_idx]
            )
            plot_idx += 1

        # Reconstruction error if provided
        if reconstructed is not None:
            self.plot_reconstruction_error(
                data, reconstructed, result,
                title="Reconstruction Error", ax=axes[plot_idx]
            )
            plot_idx += 1

        # Hide unused subplots
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)

        fig.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig

    def save_figure(self, fig: plt.Figure, filepath: str, dpi: int = 150) -> None:
        """
        Save a figure to file.

        Args:
            fig: Figure to save
            filepath: Output path
            dpi: Resolution
        """
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
