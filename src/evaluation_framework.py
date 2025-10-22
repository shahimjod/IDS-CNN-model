"""
Comprehensive evaluation framework for CNN-based Network Intrusion Detection System.

This module provides advanced evaluation metrics including False Positive Rate,
False Negative Rate, classification reports, macro/weighted averaging for
multi-class metrics, statistical significance testing, and model comparison
analysis as specified in tasks 5.2 and 5.3.
"""

import numpy as np
import pandas as pd
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from scipy import stats
from scipy.stats import ttest_ind, f_oneway, friedmanchisquare
import logging

try:
    from .performance_optimization import ProgressBar, MemoryOptimizer
except ImportError:
    from performance_optimization import ProgressBar, MemoryOptimizer

# Configure logging
logger = logging.getLogger(__name__)


class EvaluationFramework:
    """
    Comprehensive evaluation framework for intrusion detection models.
    
    Provides advanced evaluation metrics including FPR, FNR, classification reports,
    proper macro/weighted averaging for multi-class scenarios, statistical significance
    testing, and comprehensive model comparison analysis.
    """
    
    def __init__(self, results_dir: str = "results"):
        """
        Initialize the evaluation framework.
        
        Args:
            results_dir: Directory to store evaluation results
        """
        self.results_cache = {}
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.results_storage = ResultsStorage(self.results_dir)
        logger.info(f"Evaluation framework initialized with results directory: {results_dir}")
    
    def calculate_advanced_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                 y_pred_prob: Optional[np.ndarray] = None,
                                 task_type: str = 'binary',
                                 class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Calculate comprehensive advanced evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_prob: Predicted probabilities (optional)
            task_type: 'binary' or 'multiclass'
            class_names: Names of classes for classification report
            
        Returns:
            Dictionary containing all advanced metrics
        """
        logger.info(f"Calculating advanced metrics for {task_type} classification")
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Advanced precision, recall, F1-score with proper averaging
        metrics.update(self._calculate_precision_recall_f1(y_true, y_pred, task_type))
        
        # ROC-AUC with proper multi-class handling
        metrics['roc_auc'] = self._calculate_roc_auc(y_true, y_pred_prob, task_type)
        
        # False Positive Rate and False Negative Rate
        fpr, fnr = self._calculate_fpr_fnr(y_true, y_pred, task_type)
        metrics['false_positive_rate'] = fpr
        metrics['false_negative_rate'] = fnr
        
        # Classification report
        metrics['classification_report'] = self._generate_classification_report(
            y_true, y_pred, class_names, task_type
        )
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # Additional advanced metrics
        metrics.update(self._calculate_additional_metrics(y_true, y_pred, task_type))
        
        logger.info(f"Advanced metrics calculation completed - Accuracy: {metrics['accuracy']:.4f}")
        return metrics
    
    def _calculate_precision_recall_f1(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                     task_type: str) -> Dict[str, float]:
        """Calculate precision, recall, and F1-score with proper macro and weighted averaging."""
        metrics = {}
        
        if task_type == 'binary':
            metrics['precision_macro'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['precision_weighted'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['recall_macro'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['recall_weighted'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
            metrics['f1_weighted'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
        else:
            metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        return metrics
    
    def _calculate_roc_auc(self, y_true: np.ndarray, y_pred_prob: Optional[np.ndarray], 
                          task_type: str) -> float:
        """Calculate ROC-AUC score with proper handling for binary and multi-class scenarios."""
        if y_pred_prob is None:
            logger.warning("No prediction probabilities provided, ROC-AUC set to 0.0")
            return 0.0
        
        try:
            if task_type == 'binary':
                if y_pred_prob.ndim == 2 and y_pred_prob.shape[1] == 2:
                    return roc_auc_score(y_true, y_pred_prob[:, 1])
                elif y_pred_prob.ndim == 1:
                    return roc_auc_score(y_true, y_pred_prob)
                else:
                    logger.warning("Invalid probability shape for binary classification")
                    return 0.0
            else:
                if y_pred_prob.ndim == 2:
                    return roc_auc_score(y_true, y_pred_prob, multi_class='ovr', average='weighted')
                else:
                    logger.warning("Invalid probability shape for multi-class classification")
                    return 0.0
        except Exception as e:
            logger.warning(f"Could not calculate ROC-AUC: {str(e)}")
            return 0.0
    
    def _calculate_fpr_fnr(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          task_type: str) -> Tuple[float, float]:
        """Calculate False Positive Rate and False Negative Rate."""
        cm = confusion_matrix(y_true, y_pred)
        
        if task_type == 'binary' and cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        else:
            # Multi-class classification - calculate macro average
            fpr_list = []
            fnr_list = []
            
            for i in range(cm.shape[0]):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - tp - fn - fp
                
                class_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                class_fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
                
                fpr_list.append(class_fpr)
                fnr_list.append(class_fnr)
            
            fpr = np.mean(fpr_list)
            fnr = np.mean(fnr_list)
        
        return fpr, fnr
    
    def _generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     class_names: Optional[List[str]], 
                                     task_type: str) -> str:
        """Generate comprehensive classification report."""
        try:
            if class_names is None:
                unique_labels = np.unique(np.concatenate([y_true, y_pred]))
                if task_type == 'binary':
                    class_names = ['Normal', 'Attack']
                else:
                    class_names = [f'Class_{i}' for i in unique_labels]
            
            report = classification_report(
                y_true, y_pred, 
                target_names=class_names,
                digits=4,
                zero_division=0
            )
            
            return report
            
        except Exception as e:
            logger.warning(f"Could not generate classification report: {str(e)}")
            return f"Classification report generation failed: {str(e)}"
    
    def _calculate_additional_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                    task_type: str) -> Dict[str, float]:
        """Calculate additional advanced metrics."""
        metrics = {}
        cm = confusion_matrix(y_true, y_pred)
        
        if task_type == 'binary' and cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            metrics['specificity'] = specificity
            metrics['sensitivity'] = sensitivity
            metrics['balanced_accuracy'] = (sensitivity + specificity) / 2
            
            # Matthews Correlation Coefficient
            numerator = (tp * tn) - (fp * fn)
            denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            mcc = numerator / denominator if denominator > 0 else 0.0
            metrics['matthews_correlation_coefficient'] = mcc
        else:
            # Multi-class specificity and sensitivity (macro average)
            specificity_list = []
            sensitivity_list = []
            
            for i in range(cm.shape[0]):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - tp - fn - fp
                
                class_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                class_sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                
                specificity_list.append(class_specificity)
                sensitivity_list.append(class_sensitivity)
            
            metrics['specificity'] = np.mean(specificity_list)
            metrics['sensitivity'] = np.mean(sensitivity_list)
            metrics['balanced_accuracy'] = (metrics['sensitivity'] + metrics['specificity']) / 2
        
        return metrics
    
    def perform_statistical_analysis(self, model_results: Dict[str, Dict[str, Any]], 
                                   metric_name: str = 'accuracy',
                                   alpha: float = 0.05) -> Dict[str, Any]:
        """
        Perform statistical significance testing on model results.
        
        Args:
            model_results: Dictionary of model results with repeated runs
            metric_name: Metric to analyze (default: 'accuracy')
            alpha: Significance level (default: 0.05)
            
        Returns:
            Dictionary containing statistical test results
        """
        logger.info(f"Performing statistical analysis for metric: {metric_name}")
        
        # Extract metric values for each model
        model_metrics = {}
        for model_name, results in model_results.items():
            if isinstance(results, dict) and metric_name in results:
                if isinstance(results[metric_name], list):
                    model_metrics[model_name] = results[metric_name]
                else:
                    model_metrics[model_name] = [results[metric_name]]
            elif isinstance(results, list):
                # Handle list of result dictionaries
                metric_values = [r[metric_name] for r in results if metric_name in r]
                model_metrics[model_name] = metric_values
        
        if len(model_metrics) < 2:
            logger.warning("Need at least 2 models for statistical comparison")
            return {"error": "Insufficient models for statistical analysis"}
        
        analysis_results = {
            'metric_analyzed': metric_name,
            'alpha_level': alpha,
            'model_statistics': {},
            'pairwise_tests': {},
            'overall_test': {}
        }
        
        # Calculate descriptive statistics for each model
        for model_name, values in model_metrics.items():
            values = np.array(values)
            analysis_results['model_statistics'][model_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values, ddof=1)),
                'median': float(np.median(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'n_samples': len(values),
                'confidence_interval_95': self._calculate_confidence_interval(values, 0.95)
            }
        
        # Perform pairwise t-tests
        model_names = list(model_metrics.keys())
        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                model1, model2 = model_names[i], model_names[j]
                values1, values2 = model_metrics[model1], model_metrics[model2]
                
                # Perform independent t-test
                t_stat, p_value = ttest_ind(values1, values2)
                
                # Calculate effect size (Cohen's d)
                cohens_d = self._calculate_cohens_d(values1, values2)
                
                test_key = f"{model1}_vs_{model2}"
                analysis_results['pairwise_tests'][test_key] = {
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'significant': p_value < alpha,
                    'cohens_d': float(cohens_d),
                    'effect_size': self._interpret_effect_size(cohens_d)
                }
        
        # Perform overall ANOVA test
        if len(model_metrics) > 2:
            all_values = list(model_metrics.values())
            f_stat, p_value = f_oneway(*all_values)
            
            analysis_results['overall_test'] = {
                'test_type': 'ANOVA',
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'significant': p_value < alpha,
                'interpretation': 'Significant differences exist between models' if p_value < alpha else 'No significant differences between models'
            }
        
        # Perform Friedman test if we have paired data
        if all(len(values) == len(list(model_metrics.values())[0]) for values in model_metrics.values()):
            try:
                friedman_stat, friedman_p = friedmanchisquare(*model_metrics.values())
                analysis_results['overall_test']['friedman_test'] = {
                    'statistic': float(friedman_stat),
                    'p_value': float(friedman_p),
                    'significant': friedman_p < alpha
                }
            except Exception as e:
                logger.warning(f"Could not perform Friedman test: {str(e)}")
        
        logger.info(f"Statistical analysis completed for {len(model_metrics)} models")
        return analysis_results
    
    def create_performance_comparison_table(self, model_results: Dict[str, Dict[str, Any]], 
                                          metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Create comprehensive performance comparison table with rankings.
        
        Args:
            model_results: Dictionary of model results
            metrics: List of metrics to include (default: common metrics)
            
        Returns:
            DataFrame with model comparison and rankings
        """
        if metrics is None:
            metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 
                      'roc_auc', 'false_positive_rate', 'false_negative_rate']
        
        logger.info(f"Creating performance comparison table for {len(model_results)} models")
        
        comparison_data = []
        
        for model_name, results in model_results.items():
            row = {'Model': model_name}
            
            for metric in metrics:
                if metric in results:
                    value = results[metric]
                    if isinstance(value, list):
                        # Handle multiple runs
                        row[f'{metric}_mean'] = np.mean(value)
                        row[f'{metric}_std'] = np.std(value, ddof=1)
                        row[metric] = np.mean(value)  # For ranking
                    else:
                        row[metric] = value
                        row[f'{metric}_mean'] = value
                        row[f'{metric}_std'] = 0.0
                else:
                    row[metric] = np.nan
                    row[f'{metric}_mean'] = np.nan
                    row[f'{metric}_std'] = np.nan
            
            # Add timing information if available
            if 'training_time' in results:
                row['training_time'] = results['training_time']
            if 'prediction_time' in results:
                row['prediction_time'] = results['prediction_time']
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Add rankings for each metric
        for metric in metrics:
            if metric in df.columns:
                # Higher is better for most metrics, except FPR and FNR
                ascending = metric in ['false_positive_rate', 'false_negative_rate']
                df[f'{metric}_rank'] = df[metric].rank(ascending=ascending, method='min')
        
        # Calculate overall ranking (average of individual rankings)
        ranking_columns = [col for col in df.columns if col.endswith('_rank')]
        if ranking_columns:
            df['overall_rank'] = df[ranking_columns].mean(axis=1)
            df = df.sort_values('overall_rank')
        
        logger.info("Performance comparison table created successfully")
        return df
    
    def generate_model_ranking(self, comparison_df: pd.DataFrame, 
                             weights: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        Generate weighted model ranking based on multiple criteria.
        
        Args:
            comparison_df: DataFrame from create_performance_comparison_table
            weights: Dictionary of metric weights (default: equal weights)
            
        Returns:
            DataFrame with weighted rankings
        """
        logger.info("Generating weighted model ranking")
        
        # Get ranking columns
        ranking_columns = [col for col in comparison_df.columns if col.endswith('_rank')]
        base_metrics = [col.replace('_rank', '') for col in ranking_columns]
        
        if weights is None:
            weights = {metric: 1.0 for metric in base_metrics}
        
        # Normalize weights
        total_weight = sum(weights.values())
        normalized_weights = {k: v / total_weight for k, v in weights.items()}
        
        # Calculate weighted score
        weighted_scores = []
        for _, row in comparison_df.iterrows():
            score = 0
            for metric in base_metrics:
                rank_col = f'{metric}_rank'
                if rank_col in comparison_df.columns and not pd.isna(row[rank_col]):
                    weight = normalized_weights.get(metric, 0)
                    # Convert rank to score (lower rank = higher score)
                    max_rank = comparison_df[rank_col].max()
                    score += weight * (max_rank - row[rank_col] + 1) / max_rank
            weighted_scores.append(score)
        
        ranking_df = comparison_df.copy()
        ranking_df['weighted_score'] = weighted_scores
        ranking_df['final_rank'] = ranking_df['weighted_score'].rank(ascending=False, method='min')
        ranking_df = ranking_df.sort_values('final_rank')
        
        logger.info("Weighted model ranking generated successfully")
        return ranking_df
    
    def _calculate_confidence_interval(self, values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate confidence interval for a set of values."""
        n = len(values)
        mean = np.mean(values)
        std_err = stats.sem(values)
        h = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)
        return (float(mean - h), float(mean + h))
    
    def _calculate_cohens_d(self, group1: List[float], group2: List[float]) -> float:
        """Calculate Cohen's d effect size."""
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        if pooled_std == 0:
            return 0.0
        
        return (np.mean(group1) - np.mean(group2)) / pooled_std
    
    def _interpret_effect_size(self, cohens_d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"


class ResultsStorage:
    """
    Comprehensive results storage and retrieval system for model evaluation results.
    """
    
    def __init__(self, storage_dir: Union[str, Path]):
        """
        Initialize results storage system.
        
        Args:
            storage_dir: Directory to store results
        """
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
        self.metadata_file = self.storage_dir / "metadata.json"
        self.results_file = self.storage_dir / "results.pkl"
        
        # Initialize metadata if it doesn't exist
        if not self.metadata_file.exists():
            self._save_metadata({})
        
        logger.info(f"Results storage initialized at: {self.storage_dir}")
    
    def save_results(self, experiment_id: str, model_name: str, 
                    results: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Save model evaluation results with metadata.
        
        Args:
            experiment_id: Unique identifier for the experiment
            model_name: Name of the model
            results: Dictionary containing evaluation results
            metadata: Additional metadata about the experiment
        """
        logger.info(f"Saving results for experiment: {experiment_id}, model: {model_name}")
        
        # Load existing results
        all_results = self._load_results()
        
        # Create experiment entry if it doesn't exist
        if experiment_id not in all_results:
            all_results[experiment_id] = {}
        
        # Save model results
        all_results[experiment_id][model_name] = {
            'results': results,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        # Save to file
        self._save_results(all_results)
        
        # Update metadata
        self._update_metadata(experiment_id, model_name, metadata)
        
        logger.info(f"Results saved successfully for {model_name}")
    
    def load_results(self, experiment_id: Optional[str] = None, 
                    model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Load evaluation results.
        
        Args:
            experiment_id: Specific experiment ID (optional)
            model_name: Specific model name (optional)
            
        Returns:
            Dictionary containing requested results
        """
        all_results = self._load_results()
        
        if experiment_id is None:
            return all_results
        
        if experiment_id not in all_results:
            logger.warning(f"Experiment {experiment_id} not found")
            return {}
        
        if model_name is None:
            return all_results[experiment_id]
        
        if model_name not in all_results[experiment_id]:
            logger.warning(f"Model {model_name} not found in experiment {experiment_id}")
            return {}
        
        return all_results[experiment_id][model_name]
    
    def list_experiments(self) -> List[str]:
        """List all available experiment IDs."""
        all_results = self._load_results()
        return list(all_results.keys())
    
    def list_models(self, experiment_id: str) -> List[str]:
        """List all models in a specific experiment."""
        all_results = self._load_results()
        if experiment_id in all_results:
            return list(all_results[experiment_id].keys())
        return []
    
    def get_experiment_summary(self, experiment_id: str) -> Dict[str, Any]:
        """Get summary statistics for an experiment."""
        if experiment_id not in self._load_results():
            return {}
        
        experiment_data = self._load_results()[experiment_id]
        
        summary = {
            'experiment_id': experiment_id,
            'num_models': len(experiment_data),
            'models': list(experiment_data.keys()),
            'created_dates': [],
            'best_accuracy': 0.0,
            'best_model': None
        }
        
        for model_name, data in experiment_data.items():
            summary['created_dates'].append(data['timestamp'])
            
            if 'results' in data and 'accuracy' in data['results']:
                accuracy = data['results']['accuracy']
                if accuracy > summary['best_accuracy']:
                    summary['best_accuracy'] = accuracy
                    summary['best_model'] = model_name
        
        return summary
    
    def delete_results(self, experiment_id: str, model_name: Optional[str] = None) -> bool:
        """
        Delete results for an experiment or specific model.
        
        Args:
            experiment_id: Experiment ID to delete
            model_name: Specific model to delete (optional)
            
        Returns:
            True if deletion was successful
        """
        all_results = self._load_results()
        
        if experiment_id not in all_results:
            logger.warning(f"Experiment {experiment_id} not found")
            return False
        
        if model_name is None:
            # Delete entire experiment
            del all_results[experiment_id]
            logger.info(f"Deleted experiment: {experiment_id}")
        else:
            # Delete specific model
            if model_name in all_results[experiment_id]:
                del all_results[experiment_id][model_name]
                logger.info(f"Deleted model {model_name} from experiment {experiment_id}")
            else:
                logger.warning(f"Model {model_name} not found in experiment {experiment_id}")
                return False
        
        self._save_results(all_results)
        return True
    
    def export_results(self, experiment_id: str, format: str = 'json') -> str:
        """
        Export results in specified format.
        
        Args:
            experiment_id: Experiment ID to export
            format: Export format ('json', 'csv')
            
        Returns:
            Path to exported file
        """
        experiment_data = self.load_results(experiment_id)
        
        if not experiment_data:
            raise ValueError(f"No data found for experiment: {experiment_id}")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format.lower() == 'json':
            export_file = self.storage_dir / f"{experiment_id}_export_{timestamp}.json"
            with open(export_file, 'w') as f:
                json.dump(experiment_data, f, indent=2, default=str)
        
        elif format.lower() == 'csv':
            # Convert to flat structure for CSV
            flat_data = []
            for model_name, data in experiment_data.items():
                row = {'model_name': model_name, 'timestamp': data['timestamp']}
                if 'results' in data:
                    row.update(data['results'])
                if 'metadata' in data:
                    for k, v in data['metadata'].items():
                        row[f'metadata_{k}'] = v
                flat_data.append(row)
            
            df = pd.DataFrame(flat_data)
            export_file = self.storage_dir / f"{experiment_id}_export_{timestamp}.csv"
            df.to_csv(export_file, index=False)
        
        else:
            raise ValueError(f"Unsupported export format: {format}")
        
        logger.info(f"Results exported to: {export_file}")
        return str(export_file)
    
    def _load_results(self) -> Dict[str, Any]:
        """Load results from storage file."""
        if self.results_file.exists():
            try:
                with open(self.results_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.error(f"Error loading results: {str(e)}")
                return {}
        return {}
    
    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save results to storage file."""
        try:
            with open(self.results_file, 'wb') as f:
                pickle.dump(results, f)
        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load metadata from file."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading metadata: {str(e)}")
                return {}
        return {}
    
    def _save_metadata(self, metadata: Dict[str, Any]) -> None:
        """Save metadata to file."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Error saving metadata: {str(e)}")
    
    def _update_metadata(self, experiment_id: str, model_name: str, 
                        metadata: Optional[Dict[str, Any]]) -> None:
        """Update metadata for an experiment."""
        all_metadata = self._load_metadata()
        
        if experiment_id not in all_metadata:
            all_metadata[experiment_id] = {
                'created': datetime.now().isoformat(),
                'models': {}
            }
        
        all_metadata[experiment_id]['models'][model_name] = {
            'added': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        self._save_metadata(all_metadata)