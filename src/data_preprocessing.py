"""
Data preprocessing pipeline for CNN-based Network Intrusion Detection System
Handles NSL-KDD dataset loading, cleaning, encoding, normalization, and feature selection
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional, Any, Union
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.utils.class_weight import compute_class_weight
import pickle
from loguru import logger

try:
    from .constants import NSLKDDConstants, AttackTypes, FilePaths, ErrorMessages
    from .utils import save_pickle, load_pickle, print_dataframe_info, ProgressTracker
    from .performance_optimization import (
        ProgressBar, DataCache, MemoryOptimizer, get_cache, cached, 
        PerformanceMonitor, create_memory_efficient_generator, BatchProcessor
    )
except ImportError:
    from constants import NSLKDDConstants, AttackTypes, FilePaths, ErrorMessages
    from utils import save_pickle, load_pickle, print_dataframe_info, ProgressTracker
    from performance_optimization import (
        ProgressBar, DataCache, MemoryOptimizer, get_cache, cached, 
        PerformanceMonitor, create_memory_efficient_generator, BatchProcessor
    )


class NSLKDDDataLoader:
    """
    Data loader and cleaner for NSL-KDD dataset
    Handles loading, duplicate removal, missing value handling, and basic validation
    """
    
    def __init__(self):
        self.column_names = NSLKDDConstants.COLUMN_NAMES
        self.categorical_features = NSLKDDConstants.CATEGORICAL_FEATURES
        self.train_data = None
        self.test_data = None
        self.data_stats = {}
    
    @MemoryOptimizer.monitor_memory_usage
    def load_data(self, train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load NSL-KDD training and testing data files with caching and memory optimization
        
        Args:
            train_path: Path to KDDTrain+.txt file
            test_path: Path to KDDTest+.txt file
            
        Returns:
            Tuple of (train_dataframe, test_dataframe)
            
        Raises:
            FileNotFoundError: If data files are not found
            ValueError: If data format is invalid
        """
        logger.info("Loading NSL-KDD dataset...")
        
        # Validate file existence
        if not os.path.exists(train_path):
            raise FileNotFoundError(ErrorMessages.FILE_NOT_FOUND.format(filepath=train_path))
        if not os.path.exists(test_path):
            raise FileNotFoundError(ErrorMessages.FILE_NOT_FOUND.format(filepath=test_path))
        
        # Check cache for previously loaded data
        cache = get_cache()
        cache_key = f"nslkdd_data_{os.path.getmtime(train_path)}_{os.path.getmtime(test_path)}"
        cached_data = cache.get(cache_key)
        
        if cached_data is not None:
            logger.info("Loading data from cache...")
            train_df, test_df = cached_data
            self.train_data = train_df
            self.test_data = test_df
            self._generate_basic_statistics()
            return train_df, test_df
        
        try:
            with ProgressBar(2, "Loading NSL-KDD dataset") as pbar:
                # Load training data
                logger.info(f"Loading training data from {train_path}")
                train_df = pd.read_csv(train_path, names=self.column_names, header=None)
                train_df = MemoryOptimizer.optimize_dataframe_memory(train_df)
                pbar.update()
                
                # Load testing data
                logger.info(f"Loading testing data from {test_path}")
                test_df = pd.read_csv(test_path, names=self.column_names, header=None)
                test_df = MemoryOptimizer.optimize_dataframe_memory(test_df)
                pbar.update()
            
            # Basic validation
            self._validate_data_format(train_df, "training")
            self._validate_data_format(test_df, "testing")
            
            # Store data
            self.train_data = train_df
            self.test_data = test_df
            
            # Cache the loaded data
            cache.put(cache_key, (train_df, test_df))
            
            # Generate basic statistics
            self._generate_basic_statistics()
            
            logger.info(f"Successfully loaded NSL-KDD dataset:")
            logger.info(f"  Training samples: {len(train_df)}")
            logger.info(f"  Testing samples: {len(test_df)}")
            logger.info(f"  Features: {len(self.column_names) - 2}")  # Exclude attack_type and difficulty_level
            
            return train_df, test_df
            
        except Exception as e:
            logger.error(f"Error loading NSL-KDD data: {str(e)}")
            raise ValueError(f"Invalid data format: {str(e)}")
    
    def _validate_data_format(self, df: pd.DataFrame, data_type: str) -> None:
        """
        Validate the format of loaded data
        
        Args:
            df: DataFrame to validate
            data_type: Type of data (training/testing) for logging
            
        Raises:
            ValueError: If data format is invalid
        """
        # Check column count
        if len(df.columns) != len(self.column_names):
            raise ValueError(f"{data_type} data has {len(df.columns)} columns, expected {len(self.column_names)}")
        
        # Check for completely empty DataFrame
        if df.empty:
            raise ValueError(f"{data_type} data is empty")
        
        # Check for required columns
        required_cols = ['attack_type'] + self.categorical_features
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(ErrorMessages.MISSING_REQUIRED_COLUMNS.format(columns=missing_cols))
        
        logger.info(f"✓ {data_type.capitalize()} data format validation passed")
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by removing duplicates and handling missing values
        
        Args:
            df: DataFrame to clean
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning dataset...")
        
        original_shape = df.shape
        
        # Remove duplicates
        df_cleaned = df.drop_duplicates()
        duplicates_removed = original_shape[0] - df_cleaned.shape[0]
        
        if duplicates_removed > 0:
            logger.info(f"Removed {duplicates_removed} duplicate records")
        
        # Handle missing values
        missing_before = df_cleaned.isnull().sum().sum()
        
        if missing_before > 0:
            logger.info(f"Found {missing_before} missing values")
            
            # For numerical columns, fill with median
            numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if df_cleaned[col].isnull().any():
                    median_val = df_cleaned[col].median()
                    df_cleaned[col].fillna(median_val, inplace=True)
                    logger.info(f"Filled missing values in {col} with median: {median_val}")
            
            # For categorical columns, fill with mode
            categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if df_cleaned[col].isnull().any():
                    mode_val = df_cleaned[col].mode()[0] if not df_cleaned[col].mode().empty else 'unknown'
                    df_cleaned[col].fillna(mode_val, inplace=True)
                    logger.info(f"Filled missing values in {col} with mode: {mode_val}")
        
        missing_after = df_cleaned.isnull().sum().sum()
        logger.info(f"Missing values after cleaning: {missing_after}")
        
        # Reset index after cleaning
        df_cleaned = df_cleaned.reset_index(drop=True)
        
        logger.info(f"Data cleaning complete: {original_shape} -> {df_cleaned.shape}")
        
        return df_cleaned
    
    def _generate_basic_statistics(self) -> None:
        """Generate basic statistics for the loaded datasets"""
        if self.train_data is not None and self.test_data is not None:
            self.data_stats = {
                'train_samples': len(self.train_data),
                'test_samples': len(self.test_data),
                'total_features': len(self.column_names) - 2,  # Exclude target columns
                'categorical_features': len(self.categorical_features),
                'train_attack_distribution': self.train_data['attack_type'].value_counts().to_dict(),
                'test_attack_distribution': self.test_data['attack_type'].value_counts().to_dict(),
                'train_duplicates': self.train_data.duplicated().sum(),
                'test_duplicates': self.test_data.duplicated().sum(),
                'train_missing': self.train_data.isnull().sum().sum(),
                'test_missing': self.test_data.isnull().sum().sum()
            }
    
    def get_data_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the loaded data
        
        Returns:
            Dictionary containing data statistics
        """
        return self.data_stats.copy()
    
    def validate_data_integrity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform comprehensive data integrity validation
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary containing validation results
        """
        logger.info("Performing data integrity validation...")
        
        validation_results = {
            'total_samples': len(df),
            'total_features': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'data_types': df.dtypes.to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
            'categorical_unique_counts': {},
            'numerical_ranges': {},
            'potential_issues': []
        }
        
        # Check categorical features
        for col in self.categorical_features:
            if col in df.columns:
                unique_count = df[col].nunique()
                validation_results['categorical_unique_counts'][col] = unique_count
                
                # Flag if too many unique values (potential data quality issue)
                if unique_count > 1000:
                    validation_results['potential_issues'].append(
                        f"High cardinality in {col}: {unique_count} unique values"
                    )
        
        # Check numerical features
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            col_min, col_max = df[col].min(), df[col].max()
            validation_results['numerical_ranges'][col] = {'min': col_min, 'max': col_max}
            
            # Flag potential outliers or data issues
            if col_min < 0 and col not in ['duration']:  # Some features shouldn't be negative
                validation_results['potential_issues'].append(
                    f"Negative values in {col}: min = {col_min}"
                )
        
        # Check attack type distribution
        if 'attack_type' in df.columns:
            attack_counts = df['attack_type'].value_counts()
            validation_results['attack_type_distribution'] = attack_counts.to_dict()
            
            # Flag severely imbalanced classes
            min_class_count = attack_counts.min()
            max_class_count = attack_counts.max()
            imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else float('inf')
            
            if imbalance_ratio > 100:
                validation_results['potential_issues'].append(
                    f"Severe class imbalance: ratio = {imbalance_ratio:.1f}"
                )
        
        logger.info(f"Data validation complete. Found {len(validation_results['potential_issues'])} potential issues")
        
        return validation_results


class CategoryEncoder:
    """
    Handles categorical feature encoding for NSL-KDD dataset
    Uses Label Encoding for protocol_type, service, and flag columns
    """
    
    def __init__(self):
        self.encoders = {}
        self.categorical_features = NSLKDDConstants.CATEGORICAL_FEATURES
        self.is_fitted = False
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit encoders on training data and transform categorical features
        
        Args:
            df: DataFrame with categorical features to encode
            
        Returns:
            DataFrame with encoded categorical features
        """
        logger.info("Fitting and transforming categorical features...")
        
        df_encoded = df.copy()
        available_features = [f for f in self.categorical_features if f in df_encoded.columns]
        
        with ProgressBar(len(available_features), "Encoding categorical features") as pbar:
            for feature in available_features:
                logger.info(f"Encoding {feature} (unique values: {df_encoded[feature].nunique()})")
                
                # Create and fit encoder
                encoder = LabelEncoder()
                df_encoded[feature] = encoder.fit_transform(df_encoded[feature].astype(str))
                
                # Store encoder for later use
                self.encoders[feature] = encoder
                
                logger.info(f"✓ {feature} encoded: {len(encoder.classes_)} classes")
                pbar.update()
        
        self.is_fitted = True
        logger.info(f"Categorical encoding complete for {len(self.encoders)} features")
        
        return df_encoded
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform categorical features using fitted encoders
        
        Args:
            df: DataFrame with categorical features to encode
            
        Returns:
            DataFrame with encoded categorical features
            
        Raises:
            ValueError: If encoders haven't been fitted yet
        """
        if not self.is_fitted:
            raise ValueError("Encoders must be fitted before transformation")
        
        logger.info("Transforming categorical features...")
        
        df_encoded = df.copy()
        
        for feature in self.categorical_features:
            if feature in df_encoded.columns and feature in self.encoders:
                encoder = self.encoders[feature]
                
                # Handle unseen categories by mapping them to a default value
                df_feature = df_encoded[feature].astype(str)
                
                # Map unseen categories to the most frequent class
                unseen_mask = ~df_feature.isin(encoder.classes_)
                if unseen_mask.any():
                    most_frequent_class = encoder.classes_[0]  # Assuming first class is most frequent
                    df_feature.loc[unseen_mask] = most_frequent_class
                    logger.warning(f"Found {unseen_mask.sum()} unseen categories in {feature}, mapped to {most_frequent_class}")
                
                df_encoded[feature] = encoder.transform(df_feature)
        
        logger.info("Categorical transformation complete")
        
        return df_encoded
    
    def get_encoding_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about the encodings
        
        Returns:
            Dictionary containing encoding information for each feature
        """
        encoding_info = {}
        
        for feature, encoder in self.encoders.items():
            encoding_info[feature] = {
                'classes': encoder.classes_.tolist(),
                'num_classes': len(encoder.classes_),
                'class_mapping': {cls: idx for idx, cls in enumerate(encoder.classes_)}
            }
        
        return encoding_info
    
    def save_encoders(self, filepath: str) -> None:
        """
        Save fitted encoders to file
        
        Args:
            filepath: Path to save the encoders
        """
        if not self.is_fitted:
            raise ValueError("No fitted encoders to save")
        
        encoder_data = {
            'encoders': self.encoders,
            'categorical_features': self.categorical_features,
            'is_fitted': self.is_fitted
        }
        
        save_pickle(encoder_data, filepath)
        logger.info(f"Saved categorical encoders to {filepath}")
    
    def load_encoders(self, filepath: str) -> None:
        """
        Load fitted encoders from file
        
        Args:
            filepath: Path to load the encoders from
        """
        encoder_data = load_pickle(filepath)
        
        self.encoders = encoder_data['encoders']
        self.categorical_features = encoder_data['categorical_features']
        self.is_fitted = encoder_data['is_fitted']
        
        logger.info(f"Loaded categorical encoders from {filepath}")


class FeatureNormalizer:
    """
    Handles feature normalization using Min-Max scaling (0-1 range)
    """
    
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_names = None
        self.is_fitted = False
    
    def fit_transform(self, df: pd.DataFrame, exclude_columns: List[str] = None) -> pd.DataFrame:
        """
        Fit scaler on training data and transform numerical features
        
        Args:
            df: DataFrame with numerical features to normalize
            exclude_columns: List of columns to exclude from normalization
            
        Returns:
            DataFrame with normalized numerical features
        """
        logger.info("Fitting and transforming numerical features...")
        
        if exclude_columns is None:
            exclude_columns = ['attack_type', 'difficulty_level']
        
        df_normalized = df.copy()
        
        # Get numerical columns to normalize
        numerical_cols = df_normalized.select_dtypes(include=[np.number]).columns
        cols_to_normalize = [col for col in numerical_cols if col not in exclude_columns]
        
        if cols_to_normalize:
            logger.info(f"Normalizing {len(cols_to_normalize)} numerical features")
            
            # Fit and transform
            df_normalized[cols_to_normalize] = self.scaler.fit_transform(df_normalized[cols_to_normalize])
            
            self.feature_names = cols_to_normalize
            self.is_fitted = True
            
            logger.info("✓ Numerical feature normalization complete")
            
            # Log normalization statistics
            for col in cols_to_normalize[:5]:  # Show first 5 for brevity
                original_range = f"[{df[col].min():.3f}, {df[col].max():.3f}]"
                normalized_range = f"[{df_normalized[col].min():.3f}, {df_normalized[col].max():.3f}]"
                logger.info(f"  {col}: {original_range} -> {normalized_range}")
        
        return df_normalized
    
    def transform(self, df: pd.DataFrame, exclude_columns: List[str] = None) -> pd.DataFrame:
        """
        Transform numerical features using fitted scaler
        
        Args:
            df: DataFrame with numerical features to normalize
            exclude_columns: List of columns to exclude from normalization
            
        Returns:
            DataFrame with normalized numerical features
            
        Raises:
            ValueError: If scaler hasn't been fitted yet
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transformation")
        
        logger.info("Transforming numerical features...")
        
        if exclude_columns is None:
            exclude_columns = ['attack_type', 'difficulty_level']
        
        df_normalized = df.copy()
        
        # Transform only the features that were used during fitting
        if self.feature_names:
            available_features = [col for col in self.feature_names if col in df_normalized.columns]
            
            if available_features:
                df_normalized[available_features] = self.scaler.transform(df_normalized[available_features])
                logger.info(f"✓ Normalized {len(available_features)} numerical features")
        
        return df_normalized
    
    def get_normalization_info(self) -> Dict[str, Any]:
        """
        Get information about the normalization
        
        Returns:
            Dictionary containing normalization information
        """
        if not self.is_fitted:
            return {}
        
        return {
            'feature_names': self.feature_names,
            'feature_range': self.scaler.feature_range,
            'data_min': self.scaler.data_min_.tolist() if self.scaler.data_min_ is not None else None,
            'data_max': self.scaler.data_max_.tolist() if self.scaler.data_max_ is not None else None,
            'scale': self.scaler.scale_.tolist() if self.scaler.scale_ is not None else None
        }
    
    def save_scaler(self, filepath: str) -> None:
        """
        Save fitted scaler to file
        
        Args:
            filepath: Path to save the scaler
        """
        if not self.is_fitted:
            raise ValueError("No fitted scaler to save")
        
        scaler_data = {
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        
        save_pickle(scaler_data, filepath)
        logger.info(f"Saved feature scaler to {filepath}")
    
    def load_scaler(self, filepath: str) -> None:
        """
        Load fitted scaler from file
        
        Args:
            filepath: Path to load the scaler from
        """
        scaler_data = load_pickle(filepath)
        
        self.scaler = scaler_data['scaler']
        self.feature_names = scaler_data['feature_names']
        self.is_fitted = scaler_data['is_fitted']
        
        logger.info(f"Loaded feature scaler from {filepath}")


class LabelConverter:
    """
    Handles label conversion for both binary and multi-class classification tasks
    """
    
    def __init__(self):
        self.binary_mapping = AttackTypes.BINARY_MAPPING
        self.multiclass_mapping = AttackTypes.MULTICLASS_MAPPING
        self.binary_class_names = AttackTypes.BINARY_CLASS_NAMES
        self.multiclass_class_names = AttackTypes.CLASS_NAMES
    
    def convert_to_binary(self, attack_types: pd.Series) -> np.ndarray:
        """
        Convert attack types to binary classification (Normal vs Attack)
        
        Args:
            attack_types: Series containing attack type labels
            
        Returns:
            Binary labels (0 for Normal, 1 for Attack)
        """
        logger.info("Converting labels to binary classification...")
        
        # Create binary labels
        binary_labels = attack_types.map(self.binary_mapping)
        
        # Handle unknown attack types by marking them as attacks (1)
        unknown_mask = binary_labels.isnull()
        if unknown_mask.any():
            binary_labels.loc[unknown_mask] = 1
            unknown_attacks = attack_types[unknown_mask].unique()
            logger.warning(f"Found {unknown_mask.sum()} unknown attack types: {unknown_attacks}, labeled as attacks")
        
        binary_labels = binary_labels.astype(int).values
        
        # Log class distribution
        unique, counts = np.unique(binary_labels, return_counts=True)
        class_dist = dict(zip(unique, counts))
        logger.info(f"Binary classification distribution: {class_dist}")
        
        return binary_labels
    
    def convert_to_multiclass(self, attack_types: pd.Series) -> np.ndarray:
        """
        Convert attack types to multi-class classification (5 categories)
        
        Args:
            attack_types: Series containing attack type labels
            
        Returns:
            Multi-class labels (0: Normal, 1: DoS, 2: Probe, 3: R2L, 4: U2R)
        """
        logger.info("Converting labels to multi-class classification...")
        
        # Create multi-class labels
        multiclass_labels = attack_types.map(self.multiclass_mapping)
        
        # Handle unknown attack types by assigning them to DoS category (most common attack type)
        unknown_mask = multiclass_labels.isnull()
        if unknown_mask.any():
            multiclass_labels.loc[unknown_mask] = 1  # DoS category
            unknown_attacks = attack_types[unknown_mask].unique()
            logger.warning(f"Found {unknown_mask.sum()} unknown attack types: {unknown_attacks}, labeled as DoS")
        
        multiclass_labels = multiclass_labels.astype(int).values
        
        # Log class distribution
        unique, counts = np.unique(multiclass_labels, return_counts=True)
        class_dist = {self.multiclass_class_names[i]: count for i, count in zip(unique, counts)}
        logger.info(f"Multi-class classification distribution: {class_dist}")
        
        return multiclass_labels
    
    def get_class_names(self, task_type: str) -> List[str]:
        """
        Get class names for the specified task type
        
        Args:
            task_type: 'binary' or 'multiclass'
            
        Returns:
            List of class names
        """
        if task_type == 'binary':
            return self.binary_class_names
        elif task_type == 'multiclass':
            return self.multiclass_class_names
        else:
            raise ValueError(f"Invalid task type: {task_type}. Must be 'binary' or 'multiclass'")
    
    def get_label_mapping(self, task_type: str) -> Dict[str, int]:
        """
        Get label mapping for the specified task type
        
        Args:
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary mapping attack types to numeric labels
        """
        if task_type == 'binary':
            return self.binary_mapping
        elif task_type == 'multiclass':
            return self.multiclass_mapping
        else:
            raise ValueError(f"Invalid task type: {task_type}. Must be 'binary' or 'multiclass'")


class FeatureSelector:
    """
    Handles feature selection to identify top 30-35 most important features
    """
    
    def __init__(self, k_features: int = 32, selection_method: str = 'f_classif'):
        """
        Initialize feature selector
        
        Args:
            k_features: Number of top features to select (default: 32)
            selection_method: Method for feature selection ('f_classif' or 'mutual_info')
        """
        self.k_features = k_features
        self.selection_method = selection_method
        self.selector = None
        self.selected_features = None
        self.feature_scores = None
        self.is_fitted = False
    
    @cached(cache_key=None)
    def fit_transform(self, X: pd.DataFrame, y: np.ndarray, exclude_columns: List[str] = None) -> pd.DataFrame:
        """
        Fit feature selector and transform features with caching
        
        Args:
            X: Feature DataFrame
            y: Target labels
            exclude_columns: Columns to exclude from selection
            
        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting top {self.k_features} features using {self.selection_method}...")
        
        if exclude_columns is None:
            exclude_columns = ['attack_type', 'difficulty_level']
        
        # Get features to consider for selection
        available_features = [col for col in X.columns if col not in exclude_columns]
        X_features = X[available_features]
        
        logger.info(f"Considering {len(available_features)} features for selection")
        
        with ProgressBar(3, "Feature selection") as pbar:
            # Choose selection method
            if self.selection_method == 'f_classif':
                score_func = f_classif
            elif self.selection_method == 'mutual_info':
                score_func = mutual_info_classif
            else:
                raise ValueError(f"Invalid selection method: {self.selection_method}")
            pbar.update()
            
            # Create and fit selector
            self.selector = SelectKBest(score_func=score_func, k=min(self.k_features, len(available_features)))
            X_selected = self.selector.fit_transform(X_features, y)
            pbar.update()
            
            # Get selected feature names and scores
            selected_mask = self.selector.get_support()
            self.selected_features = [available_features[i] for i in range(len(available_features)) if selected_mask[i]]
            self.feature_scores = dict(zip(available_features, self.selector.scores_))
            
            self.is_fitted = True
            
            # Create DataFrame with selected features
            X_selected_df = pd.DataFrame(X_selected, columns=self.selected_features, index=X.index)
            
            # Add back excluded columns if they exist
            for col in exclude_columns:
                if col in X.columns:
                    X_selected_df[col] = X[col]
            pbar.update()
        
        logger.info(f"✓ Selected {len(self.selected_features)} features")
        logger.info(f"Top 5 features: {self.selected_features[:5]}")
        
        return X_selected_df
    
    def transform(self, X: pd.DataFrame, exclude_columns: List[str] = None) -> pd.DataFrame:
        """
        Transform features using fitted selector
        
        Args:
            X: Feature DataFrame
            exclude_columns: Columns to exclude from selection
            
        Returns:
            DataFrame with selected features
            
        Raises:
            ValueError: If selector hasn't been fitted yet
        """
        if not self.is_fitted:
            raise ValueError("Feature selector must be fitted before transformation")
        
        logger.info("Transforming features using fitted selector...")
        
        if exclude_columns is None:
            exclude_columns = ['attack_type', 'difficulty_level']
        
        # Get available selected features
        available_selected = [col for col in self.selected_features if col in X.columns]
        
        if not available_selected:
            raise ValueError("No selected features found in input DataFrame")
        
        # Create DataFrame with selected features
        X_selected_df = X[available_selected].copy()
        
        # Add back excluded columns if they exist
        for col in exclude_columns:
            if col in X.columns:
                X_selected_df[col] = X[col]
        
        logger.info(f"✓ Transformed to {len(available_selected)} selected features")
        
        return X_selected_df
    
    def get_feature_importance(self, top_n: int = None) -> Dict[str, float]:
        """
        Get feature importance scores
        
        Args:
            top_n: Number of top features to return (None for all)
            
        Returns:
            Dictionary of feature names and their importance scores
        """
        if not self.is_fitted:
            return {}
        
        # Sort features by score
        sorted_features = sorted(self.feature_scores.items(), key=lambda x: x[1], reverse=True)
        
        if top_n:
            sorted_features = sorted_features[:top_n]
        
        return dict(sorted_features)
    
    def get_selected_features(self) -> List[str]:
        """
        Get list of selected feature names
        
        Returns:
            List of selected feature names
        """
        return self.selected_features.copy() if self.selected_features else []
    
    def save_selector(self, filepath: str) -> None:
        """
        Save fitted selector to file
        
        Args:
            filepath: Path to save the selector
        """
        if not self.is_fitted:
            raise ValueError("No fitted selector to save")
        
        selector_data = {
            'selector': self.selector,
            'selected_features': self.selected_features,
            'feature_scores': self.feature_scores,
            'k_features': self.k_features,
            'selection_method': self.selection_method,
            'is_fitted': self.is_fitted
        }
        
        save_pickle(selector_data, filepath)
        logger.info(f"Saved feature selector to {filepath}")
    
    def load_selector(self, filepath: str) -> None:
        """
        Load fitted selector from file
        
        Args:
            filepath: Path to load the selector from
        """
        selector_data = load_pickle(filepath)
        
        self.selector = selector_data['selector']
        self.selected_features = selector_data['selected_features']
        self.feature_scores = selector_data['feature_scores']
        self.k_features = selector_data['k_features']
        self.selection_method = selector_data['selection_method']
        self.is_fitted = selector_data['is_fitted']
        
        logger.info(f"Loaded feature selector from {filepath}")


class DataSplitter:
    """
    Handles data splitting for train-validation-test with 70-15-15 ratio
    """
    
    def __init__(self, train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15, random_state: int = 42):
        """
        Initialize data splitter
        
        Args:
            train_ratio: Ratio for training set (default: 0.7)
            val_ratio: Ratio for validation set (default: 0.15)
            test_ratio: Ratio for test set (default: 0.15)
            random_state: Random state for reproducibility
        """
        # Validate ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
    
    def split_data(self, X: pd.DataFrame, y: np.ndarray, stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets
        
        Args:
            X: Feature DataFrame
            y: Target labels
            stratify: Whether to stratify the split based on target distribution
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info(f"Splitting data with ratios - Train: {self.train_ratio}, Val: {self.val_ratio}, Test: {self.test_ratio}")
        
        # First split: separate test set
        test_size = self.test_ratio
        stratify_y = y if stratify else None
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=stratify_y
        )
        
        # Second split: separate train and validation from remaining data
        val_size_adjusted = self.val_ratio / (self.train_ratio + self.val_ratio)
        stratify_y_temp = y_temp if stratify else None
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=self.random_state, stratify=stratify_y_temp
        )
        
        # Log split information
        logger.info(f"Data split complete:")
        logger.info(f"  Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
        logger.info(f"  Validation set: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
        logger.info(f"  Test set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        # Log class distribution for each split
        if stratify:
            self._log_class_distribution(y_train, y_val, y_test)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def _log_class_distribution(self, y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray) -> None:
        """Log class distribution for each split"""
        for split_name, y_split in [("Training", y_train), ("Validation", y_val), ("Test", y_test)]:
            unique, counts = np.unique(y_split, return_counts=True)
            total = len(y_split)
            dist_str = ", ".join([f"Class {cls}: {count} ({count/total*100:.1f}%)" for cls, count in zip(unique, counts)])
            logger.info(f"  {split_name} distribution: {dist_str}")


class ClassBalancer:
    """
    Handles class balancing using SMOTE or class weights
    """
    
    def __init__(self, method: str = 'smote', random_state: int = 42):
        """
        Initialize class balancer
        
        Args:
            method: Balancing method ('smote' or 'class_weights')
            random_state: Random state for reproducibility
        """
        if method not in ['smote', 'class_weights']:
            raise ValueError(f"Invalid method: {method}. Must be 'smote' or 'class_weights'")
        
        self.method = method
        self.random_state = random_state
        self.smote = None
        self.class_weights = None
    
    def balance_data(self, X_train: pd.DataFrame, y_train: np.ndarray) -> Union[Tuple[pd.DataFrame, np.ndarray], Dict[int, float]]:
        """
        Balance training data using the specified method
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            If SMOTE: Tuple of (balanced_X_train, balanced_y_train)
            If class_weights: Dictionary of class weights
        """
        logger.info(f"Balancing data using {self.method}...")
        
        # Log original class distribution
        unique, counts = np.unique(y_train, return_counts=True)
        original_dist = dict(zip(unique, counts))
        logger.info(f"Original class distribution: {original_dist}")
        
        if self.method == 'smote':
            return self._apply_smote(X_train, y_train)
        elif self.method == 'class_weights':
            return self._compute_class_weights(y_train)
    
    def _apply_smote(self, X_train: pd.DataFrame, y_train: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
        """Apply SMOTE oversampling with progress tracking"""
        try:
            with ProgressBar(2, "Applying SMOTE") as pbar:
                # Initialize SMOTE
                self.smote = SMOTE(random_state=self.random_state, k_neighbors=5)
                pbar.update()
                
                # Apply SMOTE
                X_balanced, y_balanced = self.smote.fit_resample(X_train, y_train)
                
                # Convert back to DataFrame
                X_balanced_df = pd.DataFrame(X_balanced, columns=X_train.columns)
                pbar.update()
            
            # Log balanced class distribution
            unique, counts = np.unique(y_balanced, return_counts=True)
            balanced_dist = dict(zip(unique, counts))
            logger.info(f"Balanced class distribution: {balanced_dist}")
            logger.info(f"✓ SMOTE applied: {len(X_train)} -> {len(X_balanced_df)} samples")
            
            return X_balanced_df, y_balanced
            
        except Exception as e:
            logger.error(f"Error applying SMOTE: {str(e)}")
            logger.warning("Falling back to original data without balancing")
            return X_train, y_train
    
    def _compute_class_weights(self, y_train: np.ndarray) -> Dict[int, float]:
        """Compute class weights for imbalanced data"""
        # Compute class weights
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        
        self.class_weights = dict(zip(classes, weights))
        
        logger.info(f"Computed class weights: {self.class_weights}")
        logger.info("✓ Class weights computed for balanced training")
        
        return self.class_weights
    
    def get_class_weights(self) -> Optional[Dict[int, float]]:
        """Get computed class weights"""
        return self.class_weights


class PreprocessingPipeline:
    """
    Main preprocessing pipeline that orchestrates all preprocessing steps
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize preprocessing pipeline
        
        Args:
            config: Configuration dictionary for preprocessing parameters
        """
        # Default configuration
        default_config = {
            'k_features': 32,
            'feature_selection_method': 'f_classif',
            'train_ratio': 0.7,
            'val_ratio': 0.15,
            'test_ratio': 0.15,
            'balance_method': 'smote',
            'random_state': 42,
            'remove_duplicates': True,
            'handle_missing_values': True
        }
        
        self.config = {**default_config, **(config or {})}
        
        # Initialize components
        self.data_loader = NSLKDDDataLoader()
        self.category_encoder = CategoryEncoder()
        self.feature_normalizer = FeatureNormalizer()
        self.label_converter = LabelConverter()
        self.feature_selector = FeatureSelector(
            k_features=self.config['k_features'],
            selection_method=self.config['feature_selection_method']
        )
        self.data_splitter = DataSplitter(
            train_ratio=self.config['train_ratio'],
            val_ratio=self.config['val_ratio'],
            test_ratio=self.config['test_ratio'],
            random_state=self.config['random_state']
        )
        self.class_balancer = ClassBalancer(
            method=self.config['balance_method'],
            random_state=self.config['random_state']
        )
        
        # Pipeline state
        self.is_fitted = False
        self.preprocessing_stats = {}
    
    @MemoryOptimizer.monitor_memory_usage
    def fit_transform_pipeline(self, train_path: str, test_path: str, task_type: str = 'binary') -> Dict[str, Any]:
        """
        Complete preprocessing pipeline for training data with performance optimization
        
        Args:
            train_path: Path to training data file
            test_path: Path to test data file
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing all preprocessed data and metadata
        """
        logger.info("Starting complete preprocessing pipeline...")
        
        with ProgressBar(9, "Preprocessing pipeline") as main_pbar:
            # Step 1: Load data
            train_df, test_df = self.data_loader.load_data(train_path, test_path)
            main_pbar.update()
            
            # Step 2: Clean data
            if self.config['remove_duplicates'] or self.config['handle_missing_values']:
                train_df = self.data_loader.clean_data(train_df)
                test_df = self.data_loader.clean_data(test_df)
            main_pbar.update()
            
            # Step 3: Encode categorical features
            train_df = self.category_encoder.fit_transform(train_df)
            test_df = self.category_encoder.transform(test_df)
            main_pbar.update()
            
            # Step 4: Convert labels
            if task_type == 'binary':
                y_train = self.label_converter.convert_to_binary(train_df['attack_type'])
                y_test = self.label_converter.convert_to_binary(test_df['attack_type'])
            else:
                y_train = self.label_converter.convert_to_multiclass(train_df['attack_type'])
                y_test = self.label_converter.convert_to_multiclass(test_df['attack_type'])
            main_pbar.update()
            
            # Step 5: Prepare features (exclude target columns)
            feature_columns = [col for col in train_df.columns if col not in ['attack_type', 'difficulty_level']]
            X_train = train_df[feature_columns]
            X_test = test_df[feature_columns]
            
            # Optimize memory usage
            X_train = MemoryOptimizer.optimize_dataframe_memory(X_train)
            X_test = MemoryOptimizer.optimize_dataframe_memory(X_test)
            main_pbar.update()
            
            # Step 6: Normalize features
            X_train = self.feature_normalizer.fit_transform(X_train)
            X_test = self.feature_normalizer.transform(X_test)
            main_pbar.update()
            
            # Step 7: Feature selection
            X_train = self.feature_selector.fit_transform(X_train, y_train)
            X_test = self.feature_selector.transform(X_test)
            main_pbar.update()
            
            # Step 8: Split training data into train/validation
            X_train_split, X_val, X_test_final, y_train_split, y_val, y_test_final = self.data_splitter.split_data(
                pd.concat([X_train, X_test]), 
                np.concatenate([y_train, y_test])
            )
            main_pbar.update()
            
            # Step 9: Balance training data
            balance_result = self.class_balancer.balance_data(X_train_split, y_train_split)
            
            if self.config['balance_method'] == 'smote':
                X_train_balanced, y_train_balanced = balance_result
                class_weights = None
            else:
                X_train_balanced, y_train_balanced = X_train_split, y_train_split
                class_weights = balance_result
            main_pbar.update()
        
        # Mark as fitted
        self.is_fitted = True
        
        # Collect preprocessing statistics
        self._collect_preprocessing_stats(train_df, test_df, X_train_balanced, y_train_balanced, X_val, y_val, X_test_final, y_test_final)
        
        # Prepare result dictionary
        result = {
            'X_train': X_train_balanced,
            'X_val': X_val,
            'X_test': X_test_final,
            'y_train': y_train_balanced,
            'y_val': y_val,
            'y_test': y_test_final,
            'class_weights': class_weights,
            'feature_names': self.feature_selector.get_selected_features(),
            'class_names': self.label_converter.get_class_names(task_type),
            'preprocessing_stats': self.preprocessing_stats,
            'task_type': task_type
        }
        
        logger.info("✓ Complete preprocessing pipeline finished successfully")
        
        return result
    
    def transform_new_data(self, data_path: str, task_type: str = 'binary') -> Dict[str, Any]:
        """
        Transform new data using fitted preprocessing pipeline
        
        Args:
            data_path: Path to new data file
            task_type: 'binary' or 'multiclass'
            
        Returns:
            Dictionary containing preprocessed data
            
        Raises:
            ValueError: If pipeline hasn't been fitted yet
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transforming new data")
        
        logger.info("Transforming new data using fitted pipeline...")
        
        # Load and clean data
        df = pd.read_csv(data_path, names=self.data_loader.column_names, header=None)
        
        if self.config['remove_duplicates'] or self.config['handle_missing_values']:
            df = self.data_loader.clean_data(df)
        
        # Transform categorical features
        df = self.category_encoder.transform(df)
        
        # Convert labels if available
        y = None
        if 'attack_type' in df.columns:
            if task_type == 'binary':
                y = self.label_converter.convert_to_binary(df['attack_type'])
            else:
                y = self.label_converter.convert_to_multiclass(df['attack_type'])
        
        # Prepare features
        feature_columns = [col for col in df.columns if col not in ['attack_type', 'difficulty_level']]
        X = df[feature_columns]
        
        # Normalize features
        X = self.feature_normalizer.transform(X)
        
        # Select features
        X = self.feature_selector.transform(X)
        
        result = {
            'X': X,
            'y': y,
            'feature_names': self.feature_selector.get_selected_features(),
            'class_names': self.label_converter.get_class_names(task_type)
        }
        
        logger.info(f"✓ Transformed {len(X)} samples with {len(X.columns)} features")
        
        return result
    
    def _collect_preprocessing_stats(self, train_df: pd.DataFrame, test_df: pd.DataFrame,
                                   X_train: pd.DataFrame, y_train: np.ndarray,
                                   X_val: pd.DataFrame, y_val: np.ndarray,
                                   X_test: pd.DataFrame, y_test: np.ndarray) -> None:
        """Collect comprehensive preprocessing statistics"""
        
        self.preprocessing_stats = {
            'original_data': {
                'train_samples': len(train_df),
                'test_samples': len(test_df),
                'total_features': len(train_df.columns) - 2,
                'train_duplicates': train_df.duplicated().sum(),
                'test_duplicates': test_df.duplicated().sum()
            },
            'processed_data': {
                'train_samples': len(X_train),
                'val_samples': len(X_val),
                'test_samples': len(X_test),
                'selected_features': len(X_train.columns),
                'feature_names': list(X_train.columns)
            },
            'class_distribution': {
                'train': dict(zip(*np.unique(y_train, return_counts=True))),
                'val': dict(zip(*np.unique(y_val, return_counts=True))),
                'test': dict(zip(*np.unique(y_test, return_counts=True)))
            },
            'encoding_info': self.category_encoder.get_encoding_info(),
            'normalization_info': self.feature_normalizer.get_normalization_info(),
            'feature_importance': self.feature_selector.get_feature_importance(top_n=10),
            'config': self.config
        }
    
    def save_pipeline(self, base_path: str) -> None:
        """
        Save all preprocessing components
        
        Args:
            base_path: Base directory path to save components
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before saving")
        
        logger.info(f"Saving preprocessing pipeline to {base_path}...")
        
        # Create directory if it doesn't exist
        os.makedirs(base_path, exist_ok=True)
        
        # Save individual components
        self.category_encoder.save_encoders(os.path.join(base_path, "category_encoder.pkl"))
        self.feature_normalizer.save_scaler(os.path.join(base_path, "feature_normalizer.pkl"))
        self.feature_selector.save_selector(os.path.join(base_path, "feature_selector.pkl"))
        
        # Save pipeline configuration and stats
        pipeline_data = {
            'config': self.config,
            'preprocessing_stats': self.preprocessing_stats,
            'is_fitted': self.is_fitted
        }
        save_pickle(pipeline_data, os.path.join(base_path, "pipeline_config.pkl"))
        
        logger.info("✓ Preprocessing pipeline saved successfully")
    
    def load_pipeline(self, base_path: str) -> None:
        """
        Load all preprocessing components
        
        Args:
            base_path: Base directory path to load components from
        """
        logger.info(f"Loading preprocessing pipeline from {base_path}...")
        
        # Load individual components
        self.category_encoder.load_encoders(os.path.join(base_path, "category_encoder.pkl"))
        self.feature_normalizer.load_scaler(os.path.join(base_path, "feature_normalizer.pkl"))
        self.feature_selector.load_selector(os.path.join(base_path, "feature_selector.pkl"))
        
        # Load pipeline configuration and stats
        pipeline_data = load_pickle(os.path.join(base_path, "pipeline_config.pkl"))
        self.config = pipeline_data['config']
        self.preprocessing_stats = pipeline_data['preprocessing_stats']
        self.is_fitted = pipeline_data['is_fitted']
        
        logger.info("✓ Preprocessing pipeline loaded successfully")
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive summary of preprocessing pipeline
        
        Returns:
            Dictionary containing preprocessing summary
        """
        if not self.is_fitted:
            return {"status": "Pipeline not fitted yet"}
        
        return {
            "status": "Pipeline fitted and ready",
            "configuration": self.config,
            "statistics": self.preprocessing_stats,
            "components": {
                "data_loader": "NSLKDDDataLoader",
                "category_encoder": f"LabelEncoder for {len(self.category_encoder.encoders)} features",
                "feature_normalizer": f"MinMaxScaler for {len(self.feature_normalizer.feature_names or [])} features",
                "feature_selector": f"SelectKBest with {self.feature_selector.k_features} features",
                "label_converter": "Binary and Multi-class conversion",
                "data_splitter": f"70-15-15 split with stratification",
                "class_balancer": f"{self.config['balance_method']} balancing"
            }
        }