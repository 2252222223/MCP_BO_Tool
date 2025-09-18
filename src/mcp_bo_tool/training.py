# pyright: reportGeneralTypeIssues=false
# pyright: reportOptionalMemberAccess=false  
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
"""
Training Engine with Hyperparameter Optimization

This module provides training functionality with integrated 
Optuna hyperparameter optimization and cross-validation.
"""

import logging
import uuid
import json
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from datetime import datetime
import shutil
import zipfile
import os
from .config import BASE_URL,DOWNLOAD_URL,get_download_url,get_static_url
# GP-specific imports
from .gp_wrapper import GPWrapper

# Import only what we need for GP training
try:
    from .hyperparameter_optimizer import HyperparameterOptimizer
except ImportError:
    HyperparameterOptimizer = None
    
try:
    from .cross_validation import CrossValidationStrategy
except ImportError:
    CrossValidationStrategy = None

from .data_utils import DataProcessor
from .data_validator import DataValidator
from .model_manager import ModelManager
from .data_preprocessing import DataPreprocessor
from .metrics_evaluator import MetricsEvaluator
from .training_monitor import TrainingMonitor
from .academic_report_generator import AcademicReportGenerator
from .html_report_generator import HTMLReportGenerator
from .visualization_generator import VisualizationGenerator


logger = logging.getLogger(__name__)



class TrainingEngine:
    """
    Handles model training with hyperparameter optimization.
    
    Features:
    - Optuna integration for hyperparameter optimization
    - Cross-validation strategies
    - Parallel training support
    - Training progress monitoring
    - Performance metrics calculation
    - Gaussian Process regression training
    """
    
    def __init__(self, models_dir: str = "trained_models"):
        """Initialize TrainingEngine."""
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        self.data_processor = DataProcessor()
        self.data_validator = DataValidator()
        self.model_manager = ModelManager(str(self.models_dir))
        self.data_preprocessor = DataPreprocessor()
        self.metrics_evaluator = MetricsEvaluator()
        self.training_monitor = TrainingMonitor()
        self.academic_report_generator = AcademicReportGenerator()
        self.report_generator = HTMLReportGenerator()
        self.visualization_generator = VisualizationGenerator()
        
        logger.info("Initialized TrainingEngine")

    def _generate_training_report(self, model_directory: Path, metadata: Dict[str, Any]) -> str:
        """
        Generate comprehensive training report and save to model directory.
        
        Args:
            model_directory: Path to model directory
            metadata: Model metadata and training results
            
        Returns:
            str: Path to the generated HTML report
        """
        try:
            # Generate HTML report using dedicated generator
            html_report_path = self.report_generator.generate_training_report_for_model_directory(model_directory, metadata)
            
            # Generate cross-validation visualizations if available
            cv_results = metadata.get('cv_results') or metadata.get('cross_validation_results')
            if cv_results:
                task_type = metadata.get('task_type', 'regression')
                target_names = self._extract_target_names(metadata)
                
                self.visualization_generator.generate_cross_validation_plots(
                    model_directory, cv_results, task_type, target_names
                )
            
            # Generate feature importance plots
            if 'feature_importance' in metadata:
                self.visualization_generator.generate_feature_importance_plots(
                    model_directory, metadata['feature_importance']
                )
            
            # Generate evaluation metrics CSV
            if 'y_true' in metadata and 'y_pred' in metadata:
                task_type = metadata.get('task_type', 'regression')
                self.visualization_generator.generate_evaluation_metrics_csv(
                    model_directory, metadata['y_true'], metadata['y_pred'], task_type
                )
            
            # Generate additional scatter plots for regression tasks
            if metadata.get('task_type') == 'regression':
                self.visualization_generator.generate_additional_scatter_plots(model_directory, metadata)
            
            logger.info(f"Training reports and visualizations generated in {model_directory}")
            return str(html_report_path) if html_report_path else "Report generated"
            
        except Exception as e:
            logger.warning(f"Failed to generate training reports: {e}")
            return "Failed to generate training reports"
    
    def _extract_target_names(self, metadata: Dict[str, Any]) -> Optional[List[str]]:
        """Extract target names from metadata."""
        target_names = None
        if isinstance(metadata.get('target_column'), list):
            target_names = metadata['target_column']
        elif isinstance(metadata.get('target_column'), str):
            target_col = metadata['target_column']
            if target_col.startswith('[') and target_col.endswith(']'):
                import ast
                try:
                    target_names = ast.literal_eval(target_col)
                except:
                    target_names = [target_col]
            else:
                target_names = [target_col]
        else:
            target_names = ['target']
        return target_names
    
    def _get_scaling_method_description(self, scaling_method: str) -> str:
        """Get description of the scaling method."""
        descriptions = {
            "standard": "StandardScaler (mean=0, std=1)",
            "minmax": "MinMaxScaler (range 0-1)",
            "robust": "RobustScaler (median-based, outlier-resistant)",
            "quantile": "QuantileTransformer (normal distribution)",
            "power": "PowerTransformer (Yeo-Johnson)"
        }
        return descriptions.get(scaling_method, f"Unknown scaling method: {scaling_method}")
    
    def _create_model_archive(self, model_directory: Path, model_id: str) -> str:
        """
        Create a ZIP archive of the complete model directory.
        
        Args:
            model_directory: Path to the model directory to archive
            model_id: Model identifier for naming the archive
            
        Returns:
            Path to the created ZIP file
        """
        try:
            # Create archives directory if it doesn't exist
            archives_dir = self.models_dir / "archives"
            archives_dir.mkdir(exist_ok=True)
            
            # Create ZIP file path with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"{model_id}_{timestamp}.zip"
            zip_path = archives_dir / zip_filename
            
            # Create ZIP archive
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Walk through all files in the model directory
                for root, dirs, files in os.walk(model_directory):
                    for file in files:
                        file_path = Path(root) / file
                        # Calculate relative path from model directory
                        arcname = file_path.relative_to(model_directory)
                        zipf.write(file_path, arcname)
                        
            # Calculate file size
            file_size = zip_path.stat().st_size
            file_size_mb = file_size / (1024 * 1024)
            
            logger.info(f"Model archive created: {zip_path} ({file_size_mb:.2f} MB)")
            
            # Update model metadata with archive information
            try:
                metadata_path = model_directory / "metadata.json"
                if metadata_path.exists():
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                    
                    # 计算相对于项目根目录的路径
                    relative_path = zip_path.relative_to(self.models_dir.parent)
                    
                    metadata['archive_info'] = {
                        'archive_path': str(zip_path),
                        'archive_filename': zip_filename,
                        'archive_size_bytes': file_size,
                        'archive_size_mb': round(file_size_mb, 2),
                        'created_at': datetime.now().isoformat(),
                        'download_url_by_model': f"/download/{model_id}",
                        'download_url_by_path': f"/download/file/{relative_path.as_posix()}",
                        'relative_path': str(relative_path.as_posix())
                    }
                    
                    with open(metadata_path, 'w', encoding='utf-8') as f:
                        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
                        
                    logger.info(f"Archive information added to model metadata")
                    
            except Exception as e:
                logger.warning(f"Could not update metadata with archive info: {e}")
            
            return str(zip_path)
            
        except Exception as e:
            logger.error(f"Failed to create model archive: {e}")
            return "Failed to create model archive"

    def _generate_performance_summary(self, cv_results: Dict[str, Any], task_type: str, scoring_metric: str) -> str:
        """
        Generate a concise one-sentence performance summary based on cross-validation results.
        
        Args:
            cv_results: Cross-validation results
            task_type: 'classification' or 'regression'
            scoring_metric: Primary scoring metric used
            
        Returns:
            A one-sentence performance summary string
        """
        try:
            test_scores = cv_results.get('test_scores', {})
            
            # Create case-insensitive lookup for metrics
            metrics_lookup = {k.lower(): k for k in test_scores.keys()}
            
            if task_type == "classification":
                # For classification, prioritize common metrics
                if 'accuracy' in metrics_lookup and test_scores[metrics_lookup['accuracy']].get('mean') is not None:
                    acc_key = metrics_lookup['accuracy']
                    acc_mean = test_scores[acc_key]['mean']
                    acc_std = test_scores[acc_key].get('std', 0)
                    summary = f"Classification model achieved {acc_mean:.3f}±{acc_std:.3f} accuracy"
                    
                    # Add F1 score if available
                    if 'f1' in metrics_lookup and test_scores[metrics_lookup['f1']].get('mean') is not None:
                        f1_key = metrics_lookup['f1']
                        f1_mean = test_scores[f1_key]['mean']
                        summary += f" and {f1_mean:.3f} F1-score"
                    elif 'f1_weighted' in metrics_lookup and test_scores[metrics_lookup['f1_weighted']].get('mean') is not None:
                        f1_key = metrics_lookup['f1_weighted']
                        f1_mean = test_scores[f1_key]['mean']
                        summary += f" and {f1_mean:.3f} weighted F1-score"
                        
                elif 'f1' in metrics_lookup and test_scores[metrics_lookup['f1']].get('mean') is not None:
                    f1_key = metrics_lookup['f1']
                    f1_mean = test_scores[f1_key]['mean']
                    f1_std = test_scores[f1_key].get('std', 0)
                    summary = f"Classification model achieved {f1_mean:.3f}±{f1_std:.3f} F1-score"
                    
                elif 'f1_weighted' in metrics_lookup and test_scores[metrics_lookup['f1_weighted']].get('mean') is not None:
                    f1_key = metrics_lookup['f1_weighted']
                    f1_mean = test_scores[f1_key]['mean']
                    f1_std = test_scores[f1_key].get('std', 0)
                    summary = f"Classification model achieved {f1_mean:.3f}±{f1_std:.3f} weighted F1-score"
                    
                elif scoring_metric.lower() in metrics_lookup and test_scores[metrics_lookup[scoring_metric.lower()]].get('mean') is not None:
                    metric_key = metrics_lookup[scoring_metric.lower()]
                    score_mean = test_scores[metric_key]['mean']
                    score_std = test_scores[metric_key].get('std', 0)
                    metric_name = scoring_metric.replace('_', ' ').title()
                    summary = f"Classification model achieved {score_mean:.3f}±{score_std:.3f} {metric_name}"
                else:
                    summary = "Classification model training completed (metrics unavailable)"
                    
            else:  # regression
                # For regression, prioritize R², MAE, MSE
                if 'r2' in metrics_lookup and test_scores[metrics_lookup['r2']].get('mean') is not None:
                    r2_key = metrics_lookup['r2']
                    r2_mean = test_scores[r2_key]['mean']
                    r2_std = test_scores[r2_key].get('std', 0)
                    summary = f"Regression model achieved R² of {r2_mean:.3f}±{r2_std:.3f}"
                    
                    # Add MAE if available
                    if 'neg_mean_absolute_error' in metrics_lookup and test_scores[metrics_lookup['neg_mean_absolute_error']].get('mean') is not None:
                        mae_key = metrics_lookup['neg_mean_absolute_error']
                        mae_mean = -test_scores[mae_key]['mean']  # Convert back to positive
                        summary += f" with MAE of {mae_mean:.3f}"
                    elif 'mean_absolute_error' in metrics_lookup and test_scores[metrics_lookup['mean_absolute_error']].get('mean') is not None:
                        mae_key = metrics_lookup['mean_absolute_error']
                        mae_mean = test_scores[mae_key]['mean']
                        summary += f" with MAE of {mae_mean:.3f}"
                    elif 'mae' in metrics_lookup and test_scores[metrics_lookup['mae']].get('mean') is not None:
                        mae_key = metrics_lookup['mae']
                        mae_mean = test_scores[mae_key]['mean']
                        summary += f" with MAE of {mae_mean:.3f}"
                        
                elif 'neg_mean_absolute_error' in metrics_lookup and test_scores[metrics_lookup['neg_mean_absolute_error']].get('mean') is not None:
                    mae_key = metrics_lookup['neg_mean_absolute_error']
                    mae_mean = -test_scores[mae_key]['mean']
                    mae_std = test_scores[mae_key].get('std', 0)
                    summary = f"Regression model achieved MAE of {mae_mean:.3f}±{mae_std:.3f}"
                    
                elif 'mean_absolute_error' in metrics_lookup and test_scores[metrics_lookup['mean_absolute_error']].get('mean') is not None:
                    mae_key = metrics_lookup['mean_absolute_error']
                    mae_mean = test_scores[mae_key]['mean']
                    mae_std = test_scores[mae_key].get('std', 0)
                    summary = f"Regression model achieved MAE of {mae_mean:.3f}±{mae_std:.3f}"
                    
                elif 'mae' in metrics_lookup and test_scores[metrics_lookup['mae']].get('mean') is not None:
                    mae_key = metrics_lookup['mae']
                    mae_mean = test_scores[mae_key]['mean']
                    mae_std = test_scores[mae_key].get('std', 0)
                    summary = f"Regression model achieved MAE of {mae_mean:.3f}±{mae_std:.3f}"
                    
                elif 'neg_mean_squared_error' in metrics_lookup and test_scores[metrics_lookup['neg_mean_squared_error']].get('mean') is not None:
                    mse_key = metrics_lookup['neg_mean_squared_error']
                    mse_mean = -test_scores[mse_key]['mean']
                    rmse_mean = np.sqrt(mse_mean)
                    summary = f"Regression model achieved RMSE of {rmse_mean:.3f}"
                    
                elif scoring_metric.lower() in metrics_lookup and test_scores[metrics_lookup[scoring_metric.lower()]].get('mean') is not None:
                    metric_key = metrics_lookup[scoring_metric.lower()]
                    score_mean = test_scores[metric_key]['mean']
                    score_std = test_scores[metric_key].get('std', 0)
                    # Handle negative metrics (convert to positive for display)
                    if scoring_metric.startswith('neg_'):
                        score_mean = -score_mean
                        metric_name = scoring_metric.replace('neg_', '').replace('_', ' ').title()
                        summary = f"Regression model achieved {metric_name} of {score_mean:.3f}±{score_std:.3f}"
                    else:
                        metric_name = scoring_metric.replace('_', ' ').title()
                        summary = f"Regression model achieved {metric_name} of {score_mean:.3f}±{score_std:.3f}"
                else:
                    summary = "Regression model training completed (metrics unavailable)"
            
            # Add cross-validation info
            cv_folds = cv_results.get('cv_folds', 5)
            summary += f" ({cv_folds}-fold CV)"
            
            return summary
            
        except Exception as e:
            logger.warning(f"Could not generate performance summary: {e}")
            return f"{task_type.title()} model training completed successfully"
    
    def _load_and_prepare_data(self, 
                              data_source: Union[str, pd.DataFrame],
                              target_column: Optional[Any] = None,
                              validate_data: bool = True) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
        """
        Load and prepare data for training.
        
        Args:
            data_source: File path or DataFrame
            target_column: Name of target column
            validate_data: Whether to validate data
            
        Returns:
            Tuple of (features_df, target_array, feature_names)
        """
        # Load data
        if isinstance(data_source, str):
            logger.info(f"Loading data from file: {data_source}")
            df = self.data_processor.load_data(data_source)
        elif isinstance(data_source, pd.DataFrame):
            logger.info("Using provided DataFrame")
            df = data_source.copy()
        else:
            raise ValueError("data_source must be a file path or pandas DataFrame")
        
        logger.info(f"Original data shape: {df.shape}")
        logger.info(f"Original data columns: {list(df.columns)}")
        
        # Separate features and target (no preprocessing here)
        if target_column:
            # Handle multi-target case (list of column names)
            if isinstance(target_column, list):
                missing_cols = [col for col in target_column if col not in df.columns]
                if missing_cols:
                    raise ValueError(f"Target columns not found: {missing_cols}")
                
                X = df.drop(columns=target_column)
                y = df[target_column].values
                logger.info(f"Using multiple target columns: {target_column}")
            else:
                # Single target case
                if target_column not in df.columns:
                    raise ValueError(f"Target column '{target_column}' not found in data")
                
                X = df.drop(columns=[target_column])
                y = df[target_column].values
        else:
            # Assume last column is target
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1].values
            target_column = df.columns[-1]
            logger.info(f"Using last column '{target_column}' as target variable")
        
        feature_names = X.columns.tolist()
        
        logger.info(f"Features and target separated: X shape={X.shape}, y shape={y.shape}")
        logger.info(f"Feature columns: {feature_names}")
        
        try:
            unique_vals = len(np.unique(y)) if hasattr(y, '__len__') else 'N/A'
            logger.info(f"Target unique values: {unique_vals}")
        except:
            logger.info("Could not determine target unique values")
        
        return X, y, feature_names 

    def train_gp_model(
        self,
        data_source: Union[str, pd.DataFrame],
        target_dimension: int = 1,
        model_name: Optional[str] = None,
        validate_data: bool = True,
        save_model: bool = True,
        scaling_method: str = "standard",
        cv_folds: int = 5,
        apply_preprocessing: bool = True,
        **model_params
    ) -> Dict[str, Any]:
        """
        Train a Gaussian Process regression model using GPWrapper.
        
        Args:
            data_source: File path or DataFrame with training data
            target_dimension: Number of target columns (taken from end of data)
            model_name: Name for the saved model (if None, auto-generates)
            validate_data: Whether to validate data quality
            save_model: Whether to save the trained model
            scaling_method: Feature scaling method ('standard', 'minmax', 'robust', 'none')
            cv_folds: Number of CV folds
            **model_params: Additional parameters for GPWrapper
            
        Returns:
            Dictionary with training results
        """
        try:
            start_time = datetime.now()
            
          
            # Generate model ID
            model_id = model_name or str(uuid.uuid4())
            
            # Load initial data to determine target columns
            if isinstance(data_source, str):
                df = self.data_processor.load_data(data_source)
            else:
                df = data_source.copy()
                
            # Handle target dimension for GP
            if target_dimension <= 0 or target_dimension > len(df.columns):
                raise ValueError(f"target_dimension must be between 1 and {len(df.columns)}, got {target_dimension}")

            target_column = df.columns[-target_dimension:].tolist()
            logger.info(f"Target columns: {target_column}")
            
            # Load and prepare data (reuse existing method)
            X, y, feature_names = self._load_and_prepare_data(
                data_source, target_column, validate_data
            )

            logger.info(f"GP Training - X shape: {X.shape}, y shape: {y.shape}")
            logger.info(f"Feature names: {feature_names}")
            logger.info(f"Target names: {target_column}")
            
            # Initialize preprocessing variables early to avoid undefined variable errors
            preprocessing_applied = False
            target_preprocessing_applied = False
            
            # Create model directory early for validation reports and data saving
            model_directory = None
            if save_model:
                model_directory = self.model_manager.create_model_directory(model_id)
            
            # Save data validation report if validation was performed
            validation_results = None
            if validate_data:
                try:
                    # Re-run validation to get results for saving
                    if isinstance(data_source, str):
                        df = self.data_processor.load_data(data_source)
                    else:
                        df = data_source.copy()
                        
                    # Create model directory for validation report and visualizations
                    if model_directory is None:
                        temp_model_dir = self.models_dir / model_id
                        temp_model_dir.mkdir(parents=True, exist_ok=True)
                    else:
                        temp_model_dir = model_directory
                    
                    # Save original raw data for future reference
                    raw_data_path = temp_model_dir / "raw_data.csv"
                    df.to_csv(raw_data_path, index=False)
                    logger.info(f"Raw training data saved to: {raw_data_path}")
                    
                    reports_dir = temp_model_dir / "reports"
                    reports_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Run validation with model directory for visualizations
                    logger.info(f"🔍 Starting data validation...")
                    logger.info(f"  DataFrame shape: {df.shape}")
                    logger.info(f"  Target column: {target_column}")
                    logger.info(f"  Task type: regression (GP)")
                    
                    validation_results = self.data_validator.validate_dataset(
                        df, target_column[0] if len(target_column) == 1 else target_column, "regression",
                        model_directory=str(temp_model_dir)
                    )
                    
                    logger.info(f"✅ Data validation completed")
                    
                    validation_report_path = reports_dir / "data_validation_report.json"
                    logger.info(f"💾 Attempting to save validation report to: {validation_report_path}")
                    
                    self.data_validator.save_validation_report(validation_results, str(validation_report_path))
                    logger.info(f"✅ Data validation report saved successfully to: {validation_report_path}")
                    
                except Exception as e:
                    logger.error(f"❌ Could not save data validation report: {e}")
                    import traceback
                    logger.error(f"   Full traceback:\n{traceback.format_exc()}")
                    validation_results = None
            else:
                # Save raw data even if validation is disabled
                try:
                    if isinstance(data_source, str):
                        df = self.data_processor.load_data(data_source)
                    else:
                        df = data_source.copy()
                        
                    if model_directory is None:
                        temp_model_dir = self.models_dir / model_id
                        temp_model_dir.mkdir(parents=True, exist_ok=True)
                    else:
                        temp_model_dir = model_directory
                    
                    raw_data_path = temp_model_dir / "raw_data.csv"
                    df.to_csv(raw_data_path, index=False)
                    logger.info(f"Raw training data saved to: {raw_data_path}")
                except Exception as e:
                    logger.warning(f"Could not save raw training data: {e}")
            
            # Apply data preprocessing if requested (reuse existing infrastructure)
            X_processed = X.copy()
            y_processed = y.copy()
            
            logger.info(f"📋 Preprocessing Check:")
            logger.info(f"  apply_preprocessing: {apply_preprocessing}")
            logger.info(f"  len(X): {len(X)}")
            logger.info(f"  X shape: {X.shape}")
            logger.info(f"  X dtypes: {X.dtypes if hasattr(X, 'dtypes') else 'No dtypes'}")
            
            if apply_preprocessing and len(X) > 0:
                try:
                    logger.info("Applying data preprocessing...")
                    from .data_preprocessing import DataPreprocessor
                    enhanced_preprocessor = DataPreprocessor(use_one_hot=False)
                    X_processed = enhanced_preprocessor.fit_transform_features(
                        X, scaling_method=scaling_method
                    )
                    preprocessing_applied = True
                    logger.info(f"Feature preprocessing completed. Shape: {X.shape} -> {X_processed.shape}")
                    
                    # Target preprocessing for GP (always regression)
                    y_processed = enhanced_preprocessor.fit_transform_target(
                        y, task_type="regression", target_scaling_method=scaling_method
                    )
                    target_preprocessing_applied = True
                    logger.info(f"Target preprocessing applied for regression task")
                    self.data_preprocessor = enhanced_preprocessor
                    
                    # Save processed data for analysis
                    if model_directory and hasattr(self, 'data_preprocessor') and self.data_preprocessor:
                        try:
                            processed_data_dir = model_directory / "processed_data"
                            processed_data_dir.mkdir(exist_ok=True)
                            
                            # Get processed feature names
                            processed_feature_names = self.data_preprocessor.get_feature_names()
                            if not processed_feature_names or len(processed_feature_names) != X_processed.shape[1]:
                                processed_feature_names = [f"feature_{i}" for i in range(X_processed.shape[1])]
                            
                            processed_X_df = pd.DataFrame(X_processed, columns=processed_feature_names)
                            processed_y_df = pd.DataFrame(y_processed, columns=target_column)
                            
                            # Save processed data
                            processed_X_path = processed_data_dir / "processed_features.csv"
                            processed_y_path = processed_data_dir / "processed_target.csv"
                            processed_combined_path = processed_data_dir / "processed_data.csv"
                            
                            processed_X_df.to_csv(processed_X_path, index=False)
                            processed_y_df.to_csv(processed_y_path, index=False)
                            processed_combined = pd.concat([processed_X_df, processed_y_df], axis=1)
                            processed_combined.to_csv(processed_combined_path, index=False)
                            
                            logger.info(f"Processed training data saved to: {processed_data_dir}")
                            logger.info(f"Processed features shape: {processed_X_df.shape}")
                            logger.info(f"Processed target shape: {processed_y_df.shape}")
                            
                        except Exception as e:
                            logger.warning(f"Could not save processed training data: {e}")
                            
                except Exception as e:
                    logger.error(f"Data preprocessing failed: {e}")
                    logger.exception("Full preprocessing error traceback:")
                    raise RuntimeError(f"Data preprocessing failed: {e}") from e
            else:
                logger.warning(f"Preprocessing SKIPPED! Conditions:")
                logger.warning(f"  apply_preprocessing: {apply_preprocessing}")
                logger.warning(f"  len(X) > 0: {len(X) > 0}")
                if not apply_preprocessing:
                    logger.info("Using raw data for GP training (preprocessing disabled)")
                    
            # Keep original data for saving
            X_original = X.copy()
            y_original = y.copy()
            original_feature_names = feature_names.copy()
            original_target_column_name = target_column
            
            # Use processed data for training
            X = X_processed
            y = y_processed
            
            # Update feature_names to match the processed data order
            if preprocessing_applied and hasattr(self, 'data_preprocessor') and self.data_preprocessor:
                if hasattr(self.data_preprocessor, 'get_feature_names'):
                    processed_feature_names = self.data_preprocessor.get_feature_names()
                    if processed_feature_names and len(processed_feature_names) == X.shape[1]:
                        feature_names = processed_feature_names
                        logger.info(f"Updated feature_names to match processed data order: {feature_names}")
                    else:
                        logger.warning(f"Could not update feature_names: preprocessor returned {len(processed_feature_names) if processed_feature_names else 0} names for {X.shape[1]} features")
                else:
                    logger.warning("Preprocessor does not have get_feature_names method, keeping original feature names")
            
            # Ensure y is properly shaped for GP training
            if hasattr(y, 'ndim') and y.ndim > 1 and y.shape[1] == 1:
                y = y.ravel()
                logger.info(f"Converted y from 2D to 1D array with shape {y.shape}")
            
            logger.info(f"Starting GP training for model: {model_id}")
            
            # Initialize GP wrapper with preprocessing disabled (we handle it above)
            gp_wrapper = GPWrapper(
                scaling_method="none",  # Disable GPWrapper's internal scaling since we preprocessed
                **model_params
            )
            
            # Fit the GP model
            gp_wrapper.fit(
                X=X,
                y=y,
                target_dimension=target_dimension,
                feature_names=feature_names,
                target_names=target_column
            )
            
            # Get training metrics
            train_metrics = gp_wrapper.evaluate(X, y)
            
            # Cross-validation evaluation
            logger.info("Performing cross-validation evaluation...")
            cv_output_dir = model_directory / "cross_validation_data"
            print("*"*100)
            print(">>> Training.train_gp_model")
            print("cv_output_dir", cv_output_dir)
            cv_results = gp_wrapper.cross_validate(
                X=X,
                y=y,
                cv_folds=cv_folds,
                data_name=model_id,
                feature_names=feature_names,
                output_dir=cv_output_dir,
                original_X=X_original,
                original_y=y_original,
                original_target_name=target_column,
                original_feature_names=original_feature_names,
                random_state=42,
                save_data=True,
                preprocessor=self.data_preprocessor,
            )
            
            # Generate performance summary
            performance_summary = gp_wrapper.generate_performance_summary(cv_results)
            
            logger.info(f"📊 GP Performance Summary: {performance_summary}")
            
            # Save model if requested
            model_path = None
            zip_path = None
            html_report_path = None
            # Save preprocessing pipeline if preprocessing was applied
            preprocessing_pipeline_path = None
            if preprocessing_applied and hasattr(self, 'data_preprocessor') and self.data_preprocessor:
                preprocessing_pipeline_path = model_directory / "preprocessing_pipeline.pkl"
                self.data_preprocessor.save_pipeline(str(preprocessing_pipeline_path))
                logger.info(f"Complete preprocessing pipeline saved to: {preprocessing_pipeline_path}")
                    
                    # Save preprocessing info as JSON for easy inspection
                preprocessing_info_path = model_directory / "preprocessing_info.json"
                with open(preprocessing_info_path, 'w') as f:
                    json.dump(self.data_preprocessor.get_preprocessing_info(), f, indent=2)
                logger.info(f"Preprocessing info saved to: {preprocessing_info_path}")
            
            
            if save_model and model_directory:

                
                # Compile comprehensive metadata for report generation
                comprehensive_metadata = {
                    'model_name': model_name or f"gp_model_{model_id}",
                    'model_id': model_id,
                    'task_type': 'regression',
                    'target_column': target_column,
                    'target_name': target_column,
                    'target_dimension': target_dimension,
                    'training_time_seconds': (datetime.now() - start_time).total_seconds(),
                    'data_shape': {
                        'n_samples': X.shape[0],
                        'n_features': X.shape[1]
                    },
                    'feature_names': feature_names,
                    'hyperparameters': gp_wrapper.best_params if hasattr(gp_wrapper, 'best_params') and gp_wrapper.best_params else {
                        'kernel': gp_wrapper.get_model_info().get('kernel', 'GP Kernel'),
                        'outcome_transform': gp_wrapper.outcome_transform,
                        'scaling_method': scaling_method
                    },
                    'performance_metrics': train_metrics,
                    'cross_validation_results': cv_results,
                    'training_completed_at': datetime.now().isoformat(),
                    'preprocessing_applied': scaling_method != "none",
                    'scaling_method': scaling_method,
                    'tool_input_details': {
                        'data_source': data_source if isinstance(data_source, str) else 'DataFrame',
                        'target_dimension': target_dimension,
                        'validate_data': validate_data,
                        'save_model': save_model,
                        'scaling_method': scaling_method,
                        'cv_folds': cv_folds,
                        'additional_model_params': model_params
                    },
                    'model': gp_wrapper.model,  # For report generation
                    'X': X.values if hasattr(X, 'values') else X,
                    'y': y,
                    'y_true': y,
                    'y_pred': gp_wrapper.predict(X)
                }
                
                # Register model with ModelManager
                # Save model using model manager
                model_path = self.model_manager.save_model(
                    model=gp_wrapper,  # Save the actual XGBoost model
                    model_id=model_id,
                    metadata=comprehensive_metadata
                )
                
                # Generate training report (reuse existing infrastructure)
                try:
                    html_report_path = self._generate_training_report(model_directory, comprehensive_metadata)
                    logger.info(f"Training report generated: {html_report_path}")
                except Exception as e:
                    logger.warning(f"Could not generate training report: {e}")
                
                
                # Generate academic report
                try:
                    # Prepare training results for academic report
                    academic_training_results = {
                        'cv_scores': cv_results,
                        'test_scores': cv_results.get('test_scores', {}),
                        'train_scores': cv_results.get('train_scores', {}),
                        'timing': cv_results.get('timing', {}),
                        'task_type': 'regression',
                        'cv_folds': cv_folds
                    }
                    
                    # Calculate model_score based on the primary scoring metric
                    model_score = 0
                    if cv_results.get('test_scores'):
                        test_scores = cv_results['test_scores']
                        # For classification, try to get the score for the specified metric
                        if 'classification' == 'classification':
                            pass
                        else:  # regression
                            # For regression, try common metrics
                            if 'R2' in test_scores:
                                model_score = test_scores['R2'].get('mean', 0)
                            elif 'MAE' in test_scores:
                                model_score = test_scores['MAE'].get('mean', 0)
                            elif 'RMSE' in test_scores:
                                model_score = test_scores['RMSE'].get('mean', 0)
                            elif 'MSE' in test_scores:
                                model_score = test_scores['MSE'].get('mean', 0)
                            elif 'MAPE' in test_scores:
                                model_score = test_scores['MAPE'].get('mean', 0)
                    
                    academic_training_results['model_score'] = model_score
                    
                    # Prepare hyperparameter optimization results if available
                    academic_hyperopt_results = None
                    if cv_results and cv_results.get('best_params'):
                        academic_hyperopt_results = {
                            'best_params': cv_results['best_params'],
                            'best_score': cv_results.get('best_score', 0),
                        }
                    
                    # Prepare comprehensive metadata for academic report
                    academic_metadata = {
                        'model_id': model_id,
                        'data_source': data_source if isinstance(data_source, str) else 'DataFrame',
                        'data_shape': comprehensive_metadata['data_shape'],  # Keep as dict, don't convert to list
                        'n_features': comprehensive_metadata['data_shape']['n_features'],
                        'target_dimension': comprehensive_metadata['target_dimension'],
                        'n_targets': comprehensive_metadata['target_dimension'],  # Use target_dimension for compatibility
                        'n_samples': comprehensive_metadata['data_shape']['n_samples'],
                        'feature_names': feature_names,
                        'target_name': comprehensive_metadata['target_name'],
                        'target_names': comprehensive_metadata['target_name'],  # For compatibility
                        'algorithm': 'XGBoost',
                        'cv_folds': cv_folds,
                        'random_state': 42,
                        'task_type': "regression",
                        'scoring_metric': "R2",
                        'preprocessing_applied': preprocessing_applied,
                        'model_params': gp_wrapper.best_params
                    }
                    
                    # Generate academic report
                    # academic_report_path = self.academic_report_generator.generate_report(
                    #     model_directory=model_directory,
                    #     model_metadata=academic_metadata,
                    #     training_results=academic_training_results,
                    #     hyperopt_results=academic_hyperopt_results,
                    #     data_validation_results=validation_results
                    # )
                    academic_report_path = self.academic_report_generator.generate_academic_report(model_directory)

                    if academic_report_path:
                        logger.info(f"Academic report generated: {academic_report_path}")
                    
                except Exception as e:
                    logger.warning(f"Failed to generate academic report: {e}")
                
                logger.info(f"Model and reports saved to directory: {model_directory}")
                
                # Create model archive
                try:
                    zip_path = self._create_model_archive(model_directory, model_id)
                    logger.info(f"Model archive created: {zip_path}")
                except Exception as e:
                    logger.warning(f"Could not create model archive: {e}")
                
                logger.info(f"GP model saved to directory: {model_directory}")
            
            # Calculate training time
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Compile results
            results = {
                'model_id': model_id,
                'task_type': 'regression',
                'target_dimension': target_dimension,
                'training_time_seconds': training_time,
                'data_shape': {
                    'n_samples': X.shape[0],
                    'n_features': X.shape[1]
                },
                'feature_names': feature_names,
                'target_names': target_column,
                'train_performance_metrics': train_metrics,
                "test_performance_metrics": cv_results.get('test_scores', {}),
                # 'cross_validation_results': cv_results,
                'test_performance_summary': performance_summary,
                'scaling_method': scaling_method,
                'model_path': str(model_path) if model_path else None
            }
            
            # Add download info if model was saved
            if save_model and zip_path:
                html_relative_path = get_static_url(html_report_path)
                zip_relative_path = get_download_url(zip_path)
                results.update({
                    "trained_report_summary_html_path": f"{html_relative_path}" if html_report_path else None,
                    "trained_details_zip_path": f"All detailed training data are saved in {zip_relative_path}, which can be downloaded by users for reproducibility and academic research reference."
                })
            
            logger.info(f"GP training completed successfully in {training_time:.2f} seconds")
            
            return results
            
        except Exception as e:
            logger.error(f"GP training failed: {str(e)}")
            raise


