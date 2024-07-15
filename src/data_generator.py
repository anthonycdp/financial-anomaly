"""
Sample financial transaction data generator for testing and demonstration.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import random

from .utils import EPSILON


class FinancialDataGenerator:
    """
    Generate synthetic financial transaction data with anomalies.

    Creates realistic financial transaction patterns including:
    - Normal transaction patterns with daily/weekly seasonality
    - Various types of anomalies (fraud, errors, unusual patterns)
    - Multiple accounts and merchants
    """

    def __init__(
        self,
        n_accounts: int = 100,
        n_merchants: int = 50,
        random_state: int = 42,
        start_date: str = "2023-01-01"
    ):
        """
        Initialize the data generator.

        Args:
            n_accounts: Number of unique accounts
            n_merchants: Number of unique merchants
            random_state: Random seed for reproducibility
            start_date: Start date for transactions
        """
        self.n_accounts = n_accounts
        self.n_merchants = n_merchants
        self.random_state = random_state
        self.start_date = pd.to_datetime(start_date)

        np.random.seed(random_state)
        random.seed(random_state)

        # Generate account profiles
        self.account_profiles = self._generate_account_profiles()

        # Merchant categories
        self.merchant_categories = {
            'grocery': {'mean': 80, 'std': 40, 'weight': 0.25},
            'restaurant': {'mean': 45, 'std': 30, 'weight': 0.15},
            'gas_station': {'mean': 55, 'std': 20, 'weight': 0.10},
            'online_shopping': {'mean': 120, 'std': 100, 'weight': 0.15},
            'entertainment': {'mean': 35, 'std': 25, 'weight': 0.10},
            'utilities': {'mean': 150, 'std': 50, 'weight': 0.05},
            'healthcare': {'mean': 200, 'std': 150, 'weight': 0.05},
            'travel': {'mean': 500, 'std': 300, 'weight': 0.05},
            'atm_withdrawal': {'mean': 200, 'std': 100, 'weight': 0.05},
            'subscription': {'mean': 25, 'std': 15, 'weight': 0.05}
        }

    def _generate_account_profiles(self) -> Dict[int, Dict[str, Any]]:
        """Generate behavioral profiles for each account."""
        profiles = {}

        for account_id in range(self.n_accounts):
            # Transaction frequency (transactions per day)
            avg_daily_txns = np.random.lognormal(mean=0.5, sigma=0.5)

            # Spending behavior
            spending_multiplier = np.random.lognormal(mean=0, sigma=0.5)

            # Preferred transaction times
            preferred_hour = np.random.randint(9, 20)
            hour_spread = np.random.uniform(2, 6)

            # Risk profile (affects anomaly generation)
            risk_score = np.random.beta(2, 5)  # Mostly low risk

            profiles[account_id] = {
                'avg_daily_txns': avg_daily_txns,
                'spending_multiplier': spending_multiplier,
                'preferred_hour': preferred_hour,
                'hour_spread': hour_spread,
                'risk_score': risk_score
            }

        return profiles

    def generate(
        self,
        n_days: int = 90,
        anomaly_rate: float = 0.05,
        anomaly_types: List[str] = None
    ) -> pd.DataFrame:
        """
        Generate synthetic transaction data.

        Args:
            n_days: Number of days to generate data for
            anomaly_rate: Proportion of anomalous transactions
            anomaly_types: Types of anomalies to include

        Returns:
            DataFrame with transactions and anomaly labels
        """
        if anomaly_types is None:
            anomaly_types = [
                'unusual_amount',
                'unusual_location',
                'unusual_time',
                'rapid_succession',
                'unusual_merchant'
            ]

        transactions = []
        current_date = self.start_date

        for day in range(n_days):
            daily_transactions = self._generate_daily_transactions(
                current_date,
                anomaly_rate,
                anomaly_types
            )
            transactions.extend(daily_transactions)
            current_date += timedelta(days=1)

        df = pd.DataFrame(transactions)

        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)

        # Add transaction ID
        df['transaction_id'] = [f'TXN{i:08d}' for i in range(len(df))]

        # Reorder columns
        columns = [
            'transaction_id', 'timestamp', 'account_id', 'merchant_id',
            'merchant_category', 'amount', 'location', 'is_anomaly',
            'anomaly_type'
        ]
        df = df[columns]

        return df

    def _generate_daily_transactions(
        self,
        date: pd.Timestamp,
        anomaly_rate: float,
        anomaly_types: List[str]
    ) -> List[Dict[str, Any]]:
        """Generate transactions for a single day."""
        transactions = []
        day_of_week = date.dayofweek

        # Weekend has fewer transactions
        weekend_factor = 0.7 if day_of_week >= 5 else 1.0

        for account_id, profile in self.account_profiles.items():
            # Determine number of transactions for this account today
            n_txns = np.random.poisson(
                profile['avg_daily_txns'] * weekend_factor
            )

            for _ in range(n_txns):
                # Determine if this transaction is anomalous
                is_anomaly = np.random.random() < anomaly_rate

                if is_anomaly:
                    txn = self._generate_anomaly_transaction(
                        date, account_id, profile, anomaly_types
                    )
                else:
                    txn = self._generate_normal_transaction(
                        date, account_id, profile
                    )

                transactions.append(txn)

        return transactions

    def _generate_normal_transaction(
        self,
        date: pd.Timestamp,
        account_id: int,
        profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate a normal transaction."""
        # Select merchant category
        category = self._select_merchant_category()
        category_params = self.merchant_categories[category]

        # Generate amount
        amount = np.random.normal(
            category_params['mean'] * profile['spending_multiplier'],
            category_params['std']
        )
        amount = max(1, round(amount, 2))  # Ensure positive

        # Generate timestamp
        hour = int(np.random.normal(
            profile['preferred_hour'],
            profile['hour_spread']
        ))
        hour = max(0, min(23, hour))
        minute = np.random.randint(0, 60)
        second = np.random.randint(0, 60)
        timestamp = date + timedelta(hours=hour, minutes=minute, seconds=second)

        # Generate merchant ID
        merchant_id = f"M{np.random.randint(1, self.n_merchants):04d}"

        # Generate location
        location = self._generate_location(normal=True)

        return {
            'timestamp': timestamp,
            'account_id': f'A{account_id:05d}',
            'merchant_id': merchant_id,
            'merchant_category': category,
            'amount': amount,
            'location': location,
            'is_anomaly': False,
            'anomaly_type': None
        }

    def _generate_anomaly_transaction(
        self,
        date: pd.Timestamp,
        account_id: int,
        profile: Dict[str, Any],
        anomaly_types: List[str]
    ) -> Dict[str, Any]:
        """Generate an anomalous transaction."""
        anomaly_type = np.random.choice(anomaly_types)

        # Start with base normal transaction
        txn = self._generate_normal_transaction(date, account_id, profile)

        # Apply anomaly
        if anomaly_type == 'unusual_amount':
            # Very large or very small amount
            if np.random.random() < 0.7:
                # Large amount (5-20x normal)
                txn['amount'] = txn['amount'] * np.random.uniform(5, 20)
            else:
                # Very small amount (potential test transaction)
                txn['amount'] = np.random.uniform(0.01, 1.0)

        elif anomaly_type == 'unusual_location':
            # Transaction from unusual location
            txn['location'] = self._generate_location(normal=False)

        elif anomaly_type == 'unusual_time':
            # Transaction at unusual hour (late night/early morning)
            hour = np.random.choice([2, 3, 4, 5])
            minute = np.random.randint(0, 60)
            txn['timestamp'] = txn['timestamp'].replace(hour=hour, minute=minute)

        elif anomaly_type == 'rapid_succession':
            # This is handled separately in post-processing
            pass

        elif anomaly_type == 'unusual_merchant':
            # Transaction at unusual merchant category
            unusual_categories = ['travel', 'healthcare']
            category = np.random.choice(unusual_categories)
            category_params = self.merchant_categories[category]
            txn['merchant_category'] = category
            txn['amount'] = np.random.normal(
                category_params['mean'] * 3,  # Higher than normal
                category_params['std']
            )

        txn['is_anomaly'] = True
        txn['anomaly_type'] = anomaly_type

        return txn

    def _select_merchant_category(self) -> str:
        """Select a merchant category based on weights."""
        categories = list(self.merchant_categories.keys())
        weights = [self.merchant_categories[c]['weight'] for c in categories]

        return np.random.choice(categories, p=weights)

    def _generate_location(self, normal: bool = True) -> str:
        """Generate a location string."""
        cities = [
            'New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
            'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose'
        ]

        if normal:
            city = np.random.choice(cities)
        else:
            # Anomalous locations
            foreign_cities = ['London', 'Paris', 'Tokyo', 'Sydney', 'Dubai']
            city = np.random.choice(foreign_cities)

        return city

    def generate_with_features(
        self,
        n_days: int = 90,
        anomaly_rate: float = 0.05
    ) -> pd.DataFrame:
        """
        Generate transaction data with additional engineered features.

        Args:
            n_days: Number of days to generate
            anomaly_rate: Proportion of anomalies

        Returns:
            DataFrame with transactions and engineered features
        """
        df = self.generate(n_days=n_days, anomaly_rate=anomaly_rate)

        # Add engineered features
        df = df.sort_values(['account_id', 'timestamp'])

        # Time features
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

        # Account-level aggregations
        account_stats = df.groupby('account_id').agg({
            'amount': ['mean', 'std', 'count']
        }).reset_index()
        account_stats.columns = ['account_id', 'account_avg_amount',
                                  'account_std_amount', 'account_txn_count']

        df = df.merge(account_stats, on='account_id', how='left')

        # Deviation from account average
        df['amount_zscore'] = (
            (df['amount'] - df['account_avg_amount']) /
            (df['account_std_amount'] + EPSILON)
        )

        # Time since last transaction
        df['time_since_last'] = df.groupby('account_id')['timestamp'].diff()
        df['time_since_last_secs'] = df['time_since_last'].dt.total_seconds().fillna(0)

        return df


def load_sample_data(
    n_samples: int = 10000,
    anomaly_rate: float = 0.05,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Load or generate sample financial transaction data.

    Args:
        n_samples: Approximate number of samples to generate
        anomaly_rate: Proportion of anomalies
        random_state: Random seed

    Returns:
        DataFrame with transaction data
    """
    # Estimate days needed for target sample count
    # Average ~500 transactions per day with 100 accounts
    n_days = max(1, n_samples // 500)

    generator = FinancialDataGenerator(
        n_accounts=100,
        n_merchants=50,
        random_state=random_state
    )

    df = generator.generate_with_features(
        n_days=n_days,
        anomaly_rate=anomaly_rate
    )

    return df


def get_simple_test_data(
    n_normal: int = 1000,
    n_anomalies: int = 50,
    n_features: int = 5,
    random_state: int = 42
) -> tuple:
    """
    Generate simple test data with clear separation.

    Args:
        n_normal: Number of normal samples
        n_anomalies: Number of anomaly samples
        n_features: Number of features
        random_state: Random seed

    Returns:
        Tuple of (X, y) where X is features and y is labels
    """
    np.random.seed(random_state)

    # Normal data: centered around 0
    X_normal = np.random.randn(n_normal, n_features)

    # Anomaly data: shifted and scaled
    X_anomaly = np.random.randn(n_anomalies, n_features) * 3 + 5

    # Combine
    X = np.vstack([X_normal, X_anomaly])
    y = np.array([0] * n_normal + [1] * n_anomalies)

    # Shuffle
    idx = np.random.permutation(len(X))
    X = X[idx]
    y = y[idx]

    return X, y


if __name__ == "__main__":
    # Generate sample data
    df = load_sample_data(n_samples=10000, anomaly_rate=0.05)

    print("Sample Financial Transaction Data")
    print("=" * 50)
    print(f"\nShape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nAnomaly Rate: {df['is_anomaly'].mean():.2%}")
    print(f"\nAnomaly Types Distribution:")
    print(df[df['is_anomaly']]['anomaly_type'].value_counts())
    print(f"\nSample Transactions:")
    print(df.head(10))
