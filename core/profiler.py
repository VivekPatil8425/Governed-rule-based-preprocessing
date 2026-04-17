"""
Data Profiler - Layer 1
Analyzes raw dataset characteristics without making preprocessing decisions.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, List
from dataclasses import dataclass, field
import warnings

warnings.filterwarnings('ignore')


@dataclass
class ColumnProfile:
    """Profile for a single column"""
    name: str
    dtype: str
    missing_count: int
    missing_rate: float
    unique_count: int
    
    # Numeric statistics
    mean: float = None
    median: float = None
    std: float = None
    min_val: float = None
    max_val: float = None
    skewness: float = None
    kurtosis: float = None
    outlier_count: int = None
    outlier_rate: float = None
    
    # Categorical statistics
    mode: Any = None
    mode_frequency: int = None
    category_counts: Dict[str, int] = field(default_factory=dict)
    cardinality: int = None
    
    # Distribution info
    distribution_type: str = None  # 'normal', 'skewed', 'uniform', 'bimodal'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to dictionary"""
        return {
            'name': self.name,
            'dtype': self.dtype,
            'missing_count': self.missing_count,
            'missing_rate': self.missing_rate,
            'unique_count': self.unique_count,
            'mean': self.mean,
            'median': self.median,
            'std': self.std,
            'min': self.min_val,
            'max': self.max_val,
            'skewness': self.skewness,
            'kurtosis': self.kurtosis,
            'outlier_count': self.outlier_count,
            'outlier_rate': self.outlier_rate,
            'mode': self.mode,
            'mode_frequency': self.mode_frequency,
            'cardinality': self.cardinality,
            'distribution_type': self.distribution_type
        }


@dataclass
class DatasetProfile:
    """Complete dataset profile"""
    row_count: int
    column_count: int
    column_profiles: Dict[str, ColumnProfile]
    correlations: pd.DataFrame = None
    overall_missing_rate: float = 0.0
    duplicate_row_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to dictionary"""
        return {
            'row_count': self.row_count,
            'column_count': self.column_count,
            'overall_missing_rate': self.overall_missing_rate,
            'duplicate_row_count': self.duplicate_row_count,
            'columns': {
                name: profile.to_dict() 
                for name, profile in self.column_profiles.items()
            }
        }


class DataProfiler:
    """
    Profiles datasets to extract statistical characteristics.
    NO preprocessing decisions are made here - only observation.
    """
    
    def __init__(self, outlier_method: str = 'iqr', outlier_threshold: float = 1.5):
        """
        Initialize profiler
        
        Args:
            outlier_method: Method for outlier detection ('iqr', 'zscore')
            outlier_threshold: Threshold for outlier detection (1.5 for IQR, 3 for z-score)
        """
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
    
    def profile(self, data: pd.DataFrame) -> DatasetProfile:
        """
        Generate comprehensive profile of the dataset
        
        Args:
            data: Input DataFrame
            
        Returns:
            DatasetProfile object with all statistics
        """
        print(f"📊 Profiling dataset: {data.shape[0]} rows × {data.shape[1]} columns")
        
        # Overall statistics
        row_count = len(data)
        column_count = len(data.columns)
        overall_missing_rate = data.isnull().sum().sum() / (row_count * column_count)
        duplicate_row_count = data.duplicated().sum()
        
        # Profile each column
        column_profiles = {}
        for col in data.columns:
            column_profiles[col] = self._profile_column(data[col], row_count)
        
        # Calculate correlations for numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        correlations = data[numeric_cols].corr() if len(numeric_cols) > 1 else None
        
        profile = DatasetProfile(
            row_count=row_count,
            column_count=column_count,
            column_profiles=column_profiles,
            correlations=correlations,
            overall_missing_rate=overall_missing_rate,
            duplicate_row_count=duplicate_row_count
        )
        
        self._print_summary(profile)
        return profile
    
    def _profile_column(self, series: pd.Series, total_rows: int) -> ColumnProfile:
        """Profile a single column"""
        name = series.name
        dtype = str(series.dtype)
        
        # Basic stats
        missing_count = series.isnull().sum()
        missing_rate = missing_count / total_rows
        unique_count = series.nunique()
        
        # Initialize profile
        profile = ColumnProfile(
            name=name,
            dtype=dtype,
            missing_count=missing_count,
            missing_rate=missing_rate,
            unique_count=unique_count
        )
        
        # Numeric column profiling
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                profile.mean = float(non_null.mean())
                profile.median = float(non_null.median())
                profile.std = float(non_null.std())
                profile.min_val = float(non_null.min())
                profile.max_val = float(non_null.max())
                
                # Skewness and kurtosis
                if len(non_null) > 2:
                    profile.skewness = float(stats.skew(non_null))
                    profile.kurtosis = float(stats.kurtosis(non_null))
                
                # Outlier detection
                outliers = self._detect_outliers(non_null)
                profile.outlier_count = len(outliers)
                profile.outlier_rate = len(outliers) / len(non_null) if len(non_null) > 0 else 0
                
                # Distribution type
                profile.distribution_type = self._classify_distribution(non_null)
        
        # Categorical column profiling
        else:
            non_null = series.dropna()
            if len(non_null) > 0:
                value_counts = non_null.value_counts()
                profile.mode = value_counts.index[0] if len(value_counts) > 0 else None
                profile.mode_frequency = int(value_counts.iloc[0]) if len(value_counts) > 0 else 0
                profile.cardinality = len(value_counts)
                
                # Store top categories (limit to 20)
                profile.category_counts = value_counts.head(20).to_dict()
        
        return profile
    
    def _detect_outliers(self, series: pd.Series) -> np.ndarray:
        """Detect outliers using specified method"""
        if self.outlier_method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - self.outlier_threshold * IQR
            upper_bound = Q3 + self.outlier_threshold * IQR
            outliers = series[(series < lower_bound) | (series > upper_bound)]
        
        elif self.outlier_method == 'zscore':
            z_scores = np.abs(stats.zscore(series))
            outliers = series[z_scores > self.outlier_threshold]
        
        else:
            outliers = pd.Series([], dtype=series.dtype)
        
        return outliers.values
    
    def _classify_distribution(self, series: pd.Series) -> str:
        """Classify distribution type based on statistical properties"""
        if len(series) < 3:
            return 'insufficient_data'
        
        skew = abs(stats.skew(series))
        kurt = stats.kurtosis(series)
        
        # Normality test
        if len(series) >= 8:  # Minimum for Shapiro-Wilk
            try:
                _, p_value = stats.shapiro(series[:5000])  # Limit sample size
                if p_value > 0.05 and skew < 0.5:
                    return 'normal'
            except:
                pass
        
        # Skewed distribution
        if skew > 1:
            return 'right_skewed'
        elif skew < -1:
            return 'left_skewed'
        
        # Uniform-like
        if abs(kurt) < 0.5:
            return 'uniform'
        
        # Heavy-tailed
        if kurt > 3:
            return 'heavy_tailed'
        
        return 'unknown'
    
    def _print_summary(self, profile: DatasetProfile):
        """Print human-readable summary"""
        print(f"\n{'='*60}")
        print(f"DATASET PROFILE SUMMARY")
        print(f"{'='*60}")
        print(f"Rows: {profile.row_count:,}")
        print(f"Columns: {profile.column_count}")
        print(f"Overall Missing Rate: {profile.overall_missing_rate:.2%}")
        print(f"Duplicate Rows: {profile.duplicate_row_count}")
        print(f"\n{'Column':<20} {'Type':<10} {'Missing':<10} {'Outliers':<10} {'Distribution':<15}")
        print(f"{'-'*75}")
        
        for col_name, col_profile in profile.column_profiles.items():
            outlier_info = f"{col_profile.outlier_rate:.1%}" if col_profile.outlier_rate is not None else "N/A"
            dist_info = col_profile.distribution_type if col_profile.distribution_type else "categorical"
            
            print(f"{col_name[:20]:<20} {col_profile.dtype[:10]:<10} "
                  f"{col_profile.missing_rate:.1%}{'':>6} {outlier_info:<10} {dist_info:<15}")
        
        print(f"{'='*60}\n")


if __name__ == "__main__":
    # Test the profiler
    np.random.seed(42)
    
    # Create sample dataset
    data = pd.DataFrame({
        'patient_id': range(1, 101),
        'age': np.random.randint(20, 80, 100),
        'glucose': np.concatenate([np.random.normal(120, 20, 90), [250, 280, 300, 310, 320, 330, 340, 350, 360, 370]]),
        'blood_pressure': np.random.normal(120, 15, 100),
        'diagnosis': np.random.choice(['Diabetes', 'Healthy', 'Pre-Diabetes'], 100),
        'income': np.random.lognormal(10, 1, 100)
    })
    
    # Introduce missing values
    data.loc[np.random.choice(100, 15, replace=False), 'glucose'] = np.nan
    data.loc[np.random.choice(100, 5, replace=False), 'diagnosis'] = np.nan
    
    # Profile the data
    profiler = DataProfiler()
    profile = profiler.profile(data)
    
    # Access specific column profile
    glucose_profile = profile.column_profiles['glucose']
    print(f"\nGlucose Profile:")
    print(f"  Skewness: {glucose_profile.skewness:.2f}")
    print(f"  Missing Rate: {glucose_profile.missing_rate:.1%}")
    print(f"  Outlier Rate: {glucose_profile.outlier_rate:.1%}")
