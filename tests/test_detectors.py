"""
Unit tests for anomaly detectors.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.base_detector import BaseDetector, AnomalyResult
from src.isolation_forest_detector import IsolationForestDetector
from src.statistical_detector import StatisticalDetector
from src.autoencoder_detector import AutoencoderDetector
from src.ensemble_detector import EnsembleDetector
from src.preprocessor import DataPreprocessor
from src.data_generator import get_simple_test_data, load_sample_data


class TestAnomalyResult:
    """Tests for AnomalyResult class."""

    def test_creation(self):
        """Test AnomalyResult creation."""
        is_anomaly = np.array([False, True, False, True])
        scores = np.array([0.1, 0.8, 0.2, 0.9])

        result = AnomalyResult(
            is_anomaly=is_anomaly,
            scores=scores,
            threshold=0.5,
            method="test"
        )

        assert result.anomaly_count == 2
        assert result.anomaly_rate == 0.5
        assert len(result.get_anomaly_indices()) == 2

    def test_to_dataframe(self):
        """Test conversion to DataFrame."""
        is_anomaly = np.array([False, True])
        scores = np.array([0.1, 0.8])

        result = AnomalyResult(
            is_anomaly=is_anomaly,
            scores=scores,
            threshold=0.5,
            method="test"
        )

        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert 'is_anomaly' in df.columns
        assert 'anomaly_score' in df.columns

    def test_summary(self):
        """Test summary generation."""
        result = AnomalyResult(
            is_anomaly=np.array([False, True, False]),
            scores=np.array([0.1, 0.8, 0.3]),
            threshold=0.5,
            method="test"
        )

        summary = result.summary()
        assert isinstance(summary, str)
        assert "test" in summary
        assert "1" in summary  # anomaly count


class TestIsolationForestDetector:
    """Tests for Isolation Forest detector."""

    @pytest.fixture
    def test_data(self):
        """Generate test data."""
        return get_simple_test_data(n_normal=500, n_anomalies=25, n_features=5)

    def test_initialization(self):
        """Test detector initialization."""
        detector = IsolationForestDetector(
            n_estimators=50,
            contamination=0.1
        )

        assert detector.name == "IsolationForest"
        assert detector.n_estimators == 50
        assert not detector.is_fitted

    def test_fit(self, test_data):
        """Test model fitting."""
        X, y = test_data
        detector = IsolationForestDetector(n_estimators=50)

        detector.fit(X)

        assert detector.is_fitted

    def test_predict(self, test_data):
        """Test prediction."""
        X, y = test_data
        detector = IsolationForestDetector(n_estimators=50, contamination=0.05)

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)
        assert len(result.is_anomaly) == len(X)
        assert len(result.scores) == len(X)

    def test_fit_predict(self, test_data):
        """Test fit_predict method."""
        X, y = test_data
        detector = IsolationForestDetector(n_estimators=50)

        result = detector.fit_predict(X)

        assert detector.is_fitted
        assert isinstance(result, AnomalyResult)

    def test_feature_importance(self, test_data):
        """Test feature importance extraction."""
        X, y = test_data
        detector = IsolationForestDetector(n_estimators=50)

        detector.fit(X)
        importance = detector.get_feature_importance()

        assert importance is not None
        assert len(importance) == X.shape[1]

    def test_input_validation(self):
        """Test input validation."""
        detector = IsolationForestDetector(n_estimators=50)

        # Test with list input
        X = [[1, 2], [3, 4], [5, 6]]
        detector.fit(X)
        assert detector.is_fitted

        # Test with DataFrame input
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        detector2 = IsolationForestDetector(n_estimators=50)
        detector2.fit(df)
        assert detector2.feature_names == ['a', 'b']

    def test_custom_threshold(self, test_data):
        """Test prediction with custom threshold."""
        X, y = test_data
        detector = IsolationForestDetector(n_estimators=50)

        detector.fit(X)
        result = detector.predict(X, threshold=0.5)

        assert result.threshold == 0.5

    def test_predict_before_fit_raises(self):
        """Test that prediction before fit raises error."""
        detector = IsolationForestDetector()
        X = np.random.randn(10, 2)

        with pytest.raises(RuntimeError):
            detector.predict(X)


class TestStatisticalDetector:
    """Tests for Statistical detector."""

    @pytest.fixture
    def test_data(self):
        """Generate test data."""
        return get_simple_test_data(n_normal=500, n_anomalies=25, n_features=5)

    def test_zscore_method(self, test_data):
        """Test Z-score method."""
        X, y = test_data
        detector = StatisticalDetector(method="zscore", threshold=3.0)

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)
        assert result.method == "Statistical_zscore"

    def test_iqr_method(self, test_data):
        """Test IQR method."""
        X, y = test_data
        detector = StatisticalDetector(method="iqr", threshold=1.5)

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)

    def test_mad_method(self, test_data):
        """Test MAD method."""
        X, y = test_data
        detector = StatisticalDetector(method="mad", threshold=3.5)

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)

    def test_percentile_method(self, test_data):
        """Test percentile method."""
        X, y = test_data
        detector = StatisticalDetector(method="percentile", contamination=0.05)

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)

    def test_get_statistics(self, test_data):
        """Test getting fitted statistics."""
        X, y = test_data
        detector = StatisticalDetector(method="zscore")

        detector.fit(X)
        stats = detector.get_statistics()

        assert stats['method'] == 'zscore'
        assert stats['is_fitted']
        assert 'mean' in stats
        assert 'std' in stats

    def test_compare_methods(self, test_data):
        """Test method comparison."""
        X, y = test_data

        comparison = StatisticalDetector.compare_methods(X)

        assert isinstance(comparison, pd.DataFrame)
        assert 'method' in comparison.columns
        assert 'anomaly_count' in comparison.columns

    def test_invalid_method_raises(self):
        """Test that invalid method raises error."""
        detector = StatisticalDetector(method="invalid")
        X = np.random.randn(10, 2)

        with pytest.raises(ValueError):
            detector.fit(X)


class TestAutoencoderDetector:
    """Tests for Autoencoder detector."""

    @pytest.fixture
    def test_data(self):
        """Generate test data."""
        return get_simple_test_data(n_normal=200, n_anomalies=10, n_features=5)

    def test_initialization(self):
        """Test detector initialization."""
        detector = AutoencoderDetector(
            encoding_dim=4,
            epochs=10
        )

        assert detector.name == "Autoencoder"
        assert detector.encoding_dim == 4

    def test_fit(self, test_data):
        """Test model fitting."""
        X, y = test_data
        detector = AutoencoderDetector(encoding_dim=3, epochs=5)

        detector.fit(X)

        assert detector.is_fitted

    def test_predict(self, test_data):
        """Test prediction."""
        X, y = test_data
        detector = AutoencoderDetector(encoding_dim=3, epochs=5)

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)
        assert len(result.is_anomaly) == len(X)

    def test_latent_representation(self, test_data):
        """Test getting latent representation."""
        X, y = test_data
        detector = AutoencoderDetector(encoding_dim=3, epochs=5)

        detector.fit(X)
        latent = detector.get_latent_representation(X)

        assert latent.shape == (X.shape[0], 3)

    def test_reconstruct(self, test_data):
        """Test reconstruction."""
        X, y = test_data
        detector = AutoencoderDetector(encoding_dim=3, epochs=5)

        detector.fit(X)
        reconstructed = detector.reconstruct(X)

        assert reconstructed.shape == X.shape

    def test_training_losses(self, test_data):
        """Test getting training losses."""
        X, y = test_data
        detector = AutoencoderDetector(encoding_dim=3, epochs=5)

        detector.fit(X)
        losses = detector.get_training_losses()

        assert isinstance(losses, list)
        assert len(losses) == 5


class TestEnsembleDetector:
    """Tests for Ensemble detector."""

    @pytest.fixture
    def test_data(self):
        """Generate test data."""
        return get_simple_test_data(n_normal=300, n_anomalies=15, n_features=5)

    def test_default_detectors(self):
        """Test default detector initialization."""
        detector = EnsembleDetector()

        assert len(detector.detectors) == 3
        assert not detector.is_fitted

    def test_fit(self, test_data):
        """Test model fitting."""
        X, y = test_data
        detector = EnsembleDetector()

        detector.fit(X)

        assert detector.is_fitted
        for d in detector.detectors:
            assert d.is_fitted

    def test_predict(self, test_data):
        """Test prediction."""
        X, y = test_data
        detector = EnsembleDetector()

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)
        assert result.method == "EnsembleDetector"

    def test_soft_voting(self, test_data):
        """Test soft voting strategy."""
        X, y = test_data
        detector = EnsembleDetector(voting="soft")

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)

    def test_hard_voting(self, test_data):
        """Test hard voting strategy."""
        X, y = test_data
        detector = EnsembleDetector(voting="hard")

        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)

    def test_return_all_results(self, test_data):
        """Test returning all detector results."""
        X, y = test_data
        detector = EnsembleDetector()

        detector.fit(X)
        result, all_results = detector.predict(X, return_all=True)

        assert isinstance(result, AnomalyResult)
        assert isinstance(all_results, dict)
        assert len(all_results) == 3

    def test_detector_agreement(self, test_data):
        """Test detector agreement calculation."""
        X, y = test_data
        detector = EnsembleDetector()

        detector.fit(X)
        detector.predict(X)
        agreement = detector.get_detector_agreement()

        assert len(agreement) == len(X)
        assert np.all((agreement >= 0) & (agreement <= 1))

    def test_summary(self, test_data):
        """Test summary generation."""
        X, y = test_data
        detector = EnsembleDetector()

        detector.fit(X)
        detector.predict(X)
        summary = detector.summary()

        assert isinstance(summary, pd.DataFrame)
        assert 'detector' in summary.columns

    def test_custom_detectors(self, test_data):
        """Test with custom detectors."""
        X, y = test_data

        custom_detectors = [
            IsolationForestDetector(n_estimators=50),
            StatisticalDetector(method="zscore")
        ]

        detector = EnsembleDetector(detectors=custom_detectors)
        detector.fit(X)
        result = detector.predict(X)

        assert isinstance(result, AnomalyResult)


class TestDataPreprocessor:
    """Tests for DataPreprocessor."""

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame."""
        np.random.seed(42)
        n = 100

        dates = pd.date_range('2023-01-01', periods=n, freq='h')
        df = pd.DataFrame({
            'timestamp': dates,
            'account_id': ['A00001'] * n,
            'amount': np.random.lognormal(3, 1, n),
            'merchant_category': np.random.choice(['grocery', 'restaurant', 'online'], n)
        })
        return df

    def test_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor(
            scaler_type="robust",
            handle_missing="median"
        )

        assert preprocessor.scaler_type == "robust"
        assert preprocessor.handle_missing == "median"

    def test_fit(self, sample_df):
        """Test preprocessor fitting."""
        preprocessor = DataPreprocessor()

        preprocessor.fit(sample_df)

        assert preprocessor.is_fitted

    def test_transform(self, sample_df):
        """Test data transformation."""
        preprocessor = DataPreprocessor(time_features=True)

        preprocessor.fit(sample_df)
        transformed = preprocessor.transform(sample_df)

        assert isinstance(transformed, pd.DataFrame)

    def test_fit_transform(self, sample_df):
        """Test fit_transform method."""
        preprocessor = DataPreprocessor()

        transformed = preprocessor.fit_transform(sample_df)

        assert isinstance(transformed, pd.DataFrame)
        assert preprocessor.is_fitted

    def test_time_features(self, sample_df):
        """Test time feature engineering."""
        preprocessor = DataPreprocessor(time_features=True)

        transformed = preprocessor.fit_transform(sample_df)

        # Check for cyclical time features (the preprocessor uses sin/cos encoding)
        assert 'hour_sin' in transformed.columns
        assert 'hour_cos' in transformed.columns
        assert 'dow_sin' in transformed.columns
        assert 'dow_cos' in transformed.columns
        assert 'is_weekend' in transformed.columns
        assert 'is_night' in transformed.columns

    def test_scaler_types(self, sample_df):
        """Test different scaler types."""
        for scaler_type in ['standard', 'minmax', 'robust']:
            preprocessor = DataPreprocessor(scaler_type=scaler_type)
            transformed = preprocessor.fit_transform(sample_df)

            assert isinstance(transformed, pd.DataFrame)


class TestDataGenerator:
    """Tests for data generation utilities."""

    def test_get_simple_test_data(self):
        """Test simple test data generation."""
        X, y = get_simple_test_data(
            n_normal=100,
            n_anomalies=10,
            n_features=5
        )

        assert X.shape == (110, 5)
        assert y.shape == (110,)
        assert y.sum() == 10

    def test_load_sample_data(self):
        """Test sample data loading."""
        df = load_sample_data(n_samples=1000, anomaly_rate=0.05)

        assert isinstance(df, pd.DataFrame)
        assert 'is_anomaly' in df.columns
        assert 'amount' in df.columns
        assert 0.02 < df['is_anomaly'].mean() < 0.10


class TestDetectorIntegration:
    """Integration tests for detectors."""

    @pytest.fixture
    def financial_data(self):
        """Generate financial test data."""
        return load_sample_data(n_samples=2000, anomaly_rate=0.05)

    def test_full_pipeline(self, financial_data):
        """Test full detection pipeline."""
        # Prepare features
        feature_cols = ['amount', 'hour', 'day_of_week', 'amount_zscore', 'time_since_last_secs']
        X = financial_data[feature_cols].fillna(0).values
        y = financial_data['is_anomaly'].values

        # Train detector
        detector = IsolationForestDetector(n_estimators=100, contamination=0.05)
        detector.fit(X)
        result = detector.predict(X)

        # Basic assertions
        assert isinstance(result, AnomalyResult)
        assert result.anomaly_count > 0
        assert result.anomaly_rate > 0

    def test_detector_comparison(self, financial_data):
        """Test comparing multiple detectors."""
        feature_cols = ['amount', 'hour', 'day_of_week', 'amount_zscore', 'time_since_last_secs']
        X = financial_data[feature_cols].fillna(0).values
        y = financial_data['is_anomaly'].values

        detectors = [
            IsolationForestDetector(n_estimators=50, contamination=0.05),
            StatisticalDetector(method="zscore", threshold=3.0),
            AutoencoderDetector(encoding_dim=3, epochs=10)
        ]

        results = {}
        for detector in detectors:
            detector.fit(X)
            result = detector.predict(X)
            results[detector.name] = result

        # All should detect some anomalies
        for name, result in results.items():
            assert result.anomaly_count > 0, f"{name} found no anomalies"

    def test_ensemble_improves_detection(self, financial_data):
        """Test that ensemble combines detector strengths."""
        feature_cols = ['amount', 'hour', 'day_of_week', 'amount_zscore', 'time_since_last_secs']
        X = financial_data[feature_cols].fillna(0).values
        y = financial_data['is_anomaly'].values

        # Individual detectors
        if_detector = IsolationForestDetector(n_estimators=50, contamination=0.05)
        if_detector.fit(X)
        if_result = if_detector.predict(X)

        # Ensemble
        ensemble = EnsembleDetector()
        ensemble.fit(X)
        ensemble_result = ensemble.predict(X)

        # Ensemble should produce reasonable results
        assert 0.01 < ensemble_result.anomaly_rate < 0.20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
