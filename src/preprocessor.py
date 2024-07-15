"""
Data preprocessing utilities for financial anomaly detection.
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
import warnings

from .utils import EPSILON


class DataPreprocessor:
    """
    Comprehensive data preprocessing for financial transaction data.

    Handles missing values, scaling, feature engineering, and data cleaning
    specifically designed for financial anomaly detection workflows.
    """

    def __init__(
        self,
        scaler_type: str = "robust",
        handle_missing: str = "median",
        remove_outliers: bool = False,
        outlier_threshold: float = 3.0,
        time_features: bool = True,
        rolling_features: bool = True,
        rolling_windows: List[int] = None
    ):
        """
        Initialize the preprocessor.

        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
            handle_missing: Strategy for missing values ('mean', 'median', 'knn', 'drop')
            remove_outliers: Whether to remove outliers during preprocessing
            outlier_threshold: Z-score threshold for outlier removal
            time_features: Whether to engineer time-based features
            rolling_features: Whether to create rolling window features
            rolling_windows: List of window sizes for rolling features
        """
        self.scaler_type = scaler_type
        self.handle_missing = handle_missing
        self.remove_outliers = remove_outliers
        self.outlier_threshold = outlier_threshold
        self.time_features = time_features
        self.rolling_features = rolling_features
        self.rolling_windows = rolling_windows or [7, 14, 30]

        self.scaler = None
        self.imputer = None
        self.is_fitted = False
        self.original_columns: List[str] = []
        self.numeric_columns: List[str] = []
        self.engineered_columns: List[str] = []

    def fit(self, df: pd.DataFrame, **kwargs) -> 'DataPreprocessor':
        """
        Fit the preprocessor to the data.

        Args:
            df: Input DataFrame with financial transaction data

        Returns:
            self: Fitted preprocessor
        """
        df = df.copy()
        self.original_columns = list(df.columns)

        # Identify numeric columns
        self.numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

        # Handle missing values
        if self.handle_missing != 'drop':
            if self.handle_missing == 'knn':
                self.imputer = KNNImputer(n_neighbors=5)
            else:
                self.imputer = SimpleImputer(strategy=self.handle_missing)

            numeric_data = df[self.numeric_columns].values
            self.imputer.fit(numeric_data)

        # Initialize scaler
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            self.scaler = RobustScaler()

        # Fit scaler on data (with feature engineering if enabled)
        df_processed = self._engineer_features(df, fit=True)
        self.scaler.fit(df_processed[self._get_final_columns(df_processed)])

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.

        Args:
            df: Input DataFrame

        Returns:
            Preprocessed DataFrame
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit() first.")

        df = df.copy()

        # Handle missing values
        if self.imputer is not None:
            df[self.numeric_columns] = self.imputer.transform(df[self.numeric_columns].values)

        # Engineer features
        df = self._engineer_features(df, fit=False)

        # Scale features
        final_columns = self._get_final_columns(df)
        df[final_columns] = self.scaler.transform(df[final_columns])

        return df[final_columns]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)

    def _engineer_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Create engineered features from the data."""
        df = df.copy()

        # Time-based features
        if self.time_features and 'timestamp' in df.columns:
            df = self._add_time_features(df)

        # Rolling window features
        if self.rolling_features and 'amount' in df.columns:
            df = self._add_rolling_features(df)

        # Transaction velocity features
        if 'account_id' in df.columns and 'timestamp' in df.columns:
            df = self._add_velocity_features(df)

        if fit:
            self.engineered_columns = [c for c in df.columns if c not in self.original_columns]

        return df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        ts = pd.to_datetime(df['timestamp'])

        df['hour'] = ts.dt.hour
        df['day_of_week'] = ts.dt.dayofweek
        df['day_of_month'] = ts.dt.day
        df['is_weekend'] = (ts.dt.dayofweek >= 5).astype(int)
        df['is_night'] = ((ts.dt.hour >= 22) | (ts.dt.hour <= 6)).astype(int)

        # Cyclical encoding for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        return df

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling window statistical features."""
        if 'account_id' in df.columns:
            # Per-account rolling features
            for window in self.rolling_windows:
                df[f'amount_rolling_mean_{window}'] = df.groupby('account_id')['amount'].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )
                df[f'amount_rolling_std_{window}'] = df.groupby('account_id')['amount'].transform(
                    lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
                )
                df[f'amount_zscore_{window}'] = (
                    (df['amount'] - df[f'amount_rolling_mean_{window}']) /
                    (df[f'amount_rolling_std_{window}'] + EPSILON)
                )
        else:
            # Global rolling features
            for window in self.rolling_windows:
                df[f'amount_rolling_mean_{window}'] = df['amount'].rolling(
                    window=window, min_periods=1
                ).mean()
                df[f'amount_rolling_std_{window}'] = df['amount'].rolling(
                    window=window, min_periods=1
                ).std().fillna(0)

        return df

    def _add_velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add transaction velocity features."""
        df = df.sort_values(['account_id', 'timestamp'])

        # Time since last transaction
        df['time_since_last'] = df.groupby('account_id')['timestamp'].diff().dt.total_seconds()
        df['time_since_last'] = df['time_since_last'].fillna(df['time_since_last'].median())

        # Transaction count in last hour/day
        df['timestamp_dt'] = pd.to_datetime(df['timestamp'])

        for account in df['account_id'].unique():
            mask = df['account_id'] == account
            account_data = df[mask].copy()

            # Count transactions in rolling time windows
            for hours in [1, 24]:
                df.loc[mask, f'txn_count_{hours}h'] = account_data.set_index('timestamp_dt').rolling(
                    f'{hours}h'
                )['amount'].count().values

        df = df.drop('timestamp_dt', axis=1)

        return df

    def _get_final_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of columns to use for final output."""
        # Prioritize numeric columns that exist
        available = [c for c in df.columns if df[c].dtype in [np.float64, np.int64, float, int]]
        return available

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform scaled data back to original scale."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted.")

        df = df.copy()
        df[self.numeric_columns] = self.scaler.inverse_transform(df[self.numeric_columns])
        return df

    def get_feature_names(self) -> List[str]:
        """Get names of features after preprocessing."""
        return self.numeric_columns + self.engineered_columns

    def summary(self) -> str:
        """Generate a summary of the preprocessor configuration."""
        return (
            f"DataPreprocessor Configuration\n"
            f"{'=' * 40}\n"
            f"Scaler: {self.scaler_type}\n"
            f"Missing value handling: {self.handle_missing}\n"
            f"Remove outliers: {self.remove_outliers}\n"
            f"Time features: {self.time_features}\n"
            f"Rolling features: {self.rolling_features}\n"
            f"Original columns: {len(self.original_columns)}\n"
            f"Engineered columns: {len(self.engineered_columns)}\n"
            f"Total features: {len(self.get_feature_names())}"
        )
