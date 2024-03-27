"""
Autoencoder-based anomaly detector implementation.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple, List
import warnings

from .base_detector import BaseDetector, AnomalyResult

# Try to import PyTorch, fall back to numpy implementation
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not available. Autoencoder will use numpy-based PCA approximation.")


if HAS_TORCH:
    class AutoencoderNetwork(nn.Module):
        """Neural network autoencoder architecture."""

        def __init__(
            self,
            input_dim: int,
            encoding_dim: int,
            hidden_dims: List[int] = None,
            dropout: float = 0.1
        ):
            super().__init__()

            if hidden_dims is None:
                # Default architecture with progressive compression
                hidden_dims = []
                current_dim = input_dim
                while current_dim > encoding_dim * 2:
                    current_dim = current_dim // 2
                    hidden_dims.append(current_dim)

            self.input_dim = input_dim
            self.encoding_dim = encoding_dim
            self.hidden_dims = hidden_dims

            # Build encoder
            encoder_layers = []
            prev_dim = input_dim
            for dim in hidden_dims:
                encoder_layers.extend([
                    nn.Linear(prev_dim, dim),
                    nn.BatchNorm1d(dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                prev_dim = dim

            encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
            self.encoder = nn.Sequential(*encoder_layers)

            # Build decoder (mirror of encoder)
            decoder_layers = []
            prev_dim = encoding_dim
            for dim in reversed(hidden_dims):
                decoder_layers.extend([
                    nn.Linear(prev_dim, dim),
                    nn.BatchNorm1d(dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                prev_dim = dim

            decoder_layers.append(nn.Linear(prev_dim, input_dim))
            self.decoder = nn.Sequential(*decoder_layers)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
            return decoded, encoded

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return self.encoder(x)

        def decode(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(x)


class AutoencoderDetector(BaseDetector):
    """
    Autoencoder-based anomaly detector.

    Uses reconstruction error to identify anomalies. The autoencoder learns
    to reconstruct normal transactions, and anomalies are detected based on
    high reconstruction error.

    Falls back to PCA-based reconstruction when PyTorch is not available.
    """

    def __init__(
        self,
        encoding_dim: int = 8,
        hidden_dims: List[int] = None,
        latent_dim: Optional[int] = None,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        dropout: float = 0.1,
        contamination: float = 0.1,
        threshold_percentile: float = 95,
        device: str = "auto",
        random_state: int = 42,
        verbose: bool = False
    ):
        """
        Initialize the Autoencoder detector.

        Args:
            encoding_dim: Size of the bottleneck layer
            hidden_dims: List of hidden layer dimensions
            latent_dim: Alias for encoding_dim
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate for optimizer
            dropout: Dropout rate
            contamination: Expected proportion of anomalies
            threshold_percentile: Percentile for anomaly threshold
            device: Device to use ('auto', 'cpu', 'cuda')
            random_state: Random seed
            verbose: Whether to print training progress
        """
        super().__init__(name="Autoencoder")

        self.encoding_dim = latent_dim or encoding_dim
        self.hidden_dims = hidden_dims
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.contamination = contamination
        self.threshold_percentile = threshold_percentile
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

        self.model = None
        self.optimizer = None
        self.criterion = None
        self._training_losses: List[float] = []
        self._threshold: Optional[float] = None

        # For PCA fallback
        self._pca_components = None
        self._pca_mean = None

    def _get_device(self) -> str:
        """Determine the device to use."""
        if not HAS_TORCH:
            return "cpu"

        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def fit(self, X: np.ndarray, **kwargs) -> 'AutoencoderDetector':
        """
        Fit the autoencoder model.

        Args:
            X: Training data

        Returns:
            self: Fitted detector
        """
        X = self._validate_input(X)

        if HAS_TORCH:
            self._fit_torch(X)
        else:
            self._fit_pca(X)

        self.is_fitted = True
        return self

    def _fit_torch(self, X: np.ndarray) -> None:
        """Fit using PyTorch autoencoder."""
        device = self._get_device()

        # Set random seed
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        # Create model
        self.model = AutoencoderNetwork(
            input_dim=X.shape[1],
            encoding_dim=self.encoding_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout
        ).to(device)

        # Create optimizer and loss function
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )
        self.criterion = nn.MSELoss()

        # Prepare data
        X_tensor = torch.FloatTensor(X).to(device)
        dataset = TensorDataset(X_tensor, X_tensor)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True  # Avoid BatchNorm issues with single-sample batches
        )

        # Training loop
        self._training_losses = []
        self.model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_x, _ in dataloader:
                self.optimizer.zero_grad()

                reconstructed, _ = self.model(batch_x)
                loss = self.criterion(reconstructed, batch_x)

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            self._training_losses.append(avg_loss)

            if self.verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.6f}")

        # Compute threshold on training data
        self.model.eval()
        with torch.no_grad():
            reconstructed, _ = self.model(X_tensor)
            reconstruction_errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1)
            self._threshold = np.percentile(
                reconstruction_errors.cpu().numpy(),
                self.threshold_percentile
            )

    def _fit_pca(self, X: np.ndarray) -> None:
        """Fit using PCA-based reconstruction (fallback when PyTorch unavailable)."""
        from sklearn.decomposition import PCA

        # Center the data
        self._pca_mean = np.mean(X, axis=0)
        X_centered = X - self._pca_mean

        # Fit PCA
        n_components = min(self.encoding_dim, X.shape[1], X.shape[0])
        pca = PCA(n_components=n_components)
        pca.fit(X_centered)

        self._pca_components = pca.components_

        # Compute reconstruction errors on training data
        X_projected = X_centered @ self._pca_components.T
        X_reconstructed = X_projected @ self._pca_components + self._pca_mean
        reconstruction_errors = np.mean((X - X_reconstructed) ** 2, axis=1)

        self._threshold = np.percentile(reconstruction_errors, self.threshold_percentile)

    def predict(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None,
        **kwargs
    ) -> AnomalyResult:
        """
        Predict anomalies using reconstruction error.

        Args:
            X: Data to analyze
            threshold: Optional custom threshold

        Returns:
            AnomalyResult with detection results
        """
        self._check_fitted()
        X = self._validate_input(X)

        if HAS_TORCH:
            scores = self._predict_torch(X)
        else:
            scores = self._predict_pca(X)

        if threshold is None:
            threshold = self._threshold

        is_anomaly = scores > threshold

        return AnomalyResult(
            is_anomaly=is_anomaly,
            scores=scores,
            threshold=threshold,
            method=self.name,
            metadata={
                'encoding_dim': self.encoding_dim,
                'epochs': self.epochs,
                'threshold_percentile': self.threshold_percentile,
                'n_samples': X.shape[0]
            }
        )

    def _predict_torch(self, X: np.ndarray) -> np.ndarray:
        """Get reconstruction errors using PyTorch model."""
        device = self._get_device()
        self.model.eval()

        X_tensor = torch.FloatTensor(X).to(device)

        with torch.no_grad():
            reconstructed, encoded = self.model(X_tensor)
            reconstruction_errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1)

        return reconstruction_errors.cpu().numpy()

    def _predict_pca(self, X: np.ndarray) -> np.ndarray:
        """Get reconstruction errors using PCA."""
        X_centered = X - self._pca_mean
        X_projected = X_centered @ self._pca_components.T
        X_reconstructed = X_projected @ self._pca_components + self._pca_mean
        return np.mean((X - X_reconstructed) ** 2, axis=1)

    def get_training_losses(self) -> List[float]:
        """Get the training loss history."""
        return self._training_losses.copy()

    def get_latent_representation(self, X: np.ndarray) -> np.ndarray:
        """
        Get the latent (encoded) representation of the data.

        Args:
            X: Input data

        Returns:
            Latent representation array
        """
        self._check_fitted()
        X = self._validate_input(X)

        if HAS_TORCH:
            device = self._get_device()
            self.model.eval()
            X_tensor = torch.FloatTensor(X).to(device)

            with torch.no_grad():
                encoded = self.model.encode(X_tensor)

            return encoded.cpu().numpy()
        else:
            # Use PCA projection as latent representation
            X_centered = X - self._pca_mean
            return X_centered @ self._pca_components.T

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """
        Reconstruct the input data.

        Args:
            X: Input data

        Returns:
            Reconstructed data
        """
        self._check_fitted()
        X = self._validate_input(X)

        if HAS_TORCH:
            device = self._get_device()
            self.model.eval()
            X_tensor = torch.FloatTensor(X).to(device)

            with torch.no_grad():
                reconstructed, _ = self.model(X_tensor)

            return reconstructed.cpu().numpy()
        else:
            X_centered = X - self._pca_mean
            X_projected = X_centered @ self._pca_components.T
            return X_projected @ self._pca_components + self._pca_mean

    def save_model(self, filepath: str) -> None:
        """Save the trained model to a file."""
        if not self.is_fitted:
            raise RuntimeError("Model has not been fitted.")

        if HAS_TORCH:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'encoding_dim': self.encoding_dim,
                'hidden_dims': self.hidden_dims,
                'input_dim': self.model.input_dim,
                'threshold': self._threshold
            }, filepath)
        else:
            np.savez(
                filepath,
                pca_components=self._pca_components,
                pca_mean=self._pca_mean,
                threshold=self._threshold
            )

    def load_model(self, filepath: str) -> 'AutoencoderDetector':
        """Load a trained model from a file."""
        if HAS_TORCH:
            checkpoint = torch.load(filepath)
            self.model = AutoencoderNetwork(
                input_dim=checkpoint['input_dim'],
                encoding_dim=checkpoint['encoding_dim'],
                hidden_dims=checkpoint['hidden_dims'],
                dropout=self.dropout
            )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self._threshold = checkpoint['threshold']
        else:
            data = np.load(filepath)
            self._pca_components = data['pca_components']
            self._pca_mean = data['pca_mean']
            self._threshold = float(data['threshold'])

        self.is_fitted = True
        return self

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        backend = "PyTorch" if HAS_TORCH else "PCA"
        return (
            f"AutoencoderDetector("
            f"encoding_dim={self.encoding_dim}, "
            f"backend={backend}, "
            f"status={status})"
        )
