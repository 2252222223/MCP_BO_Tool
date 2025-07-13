"""
Random Forest Core Implementation

This module provides the RandomForestWrapper class that encapsulates 
scikit-learn's random forest algorithms with enhanced functionality.
"""

import logging
from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import joblib
import warnings
from .cross_validation import CrossValidationStrategy
import asyncio
import json
import os
import uuid
from datetime import datetime
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)



class RandomForestWrapper:
    """
    Wrapper class for Random Forest algorithms with enhanced functionality.
    
    Supports both regression and classification tasks with automatic
    feature importance calculation and model interpretability enhancements.
    """
    
    def __init__(self, 
                 task_type: str = "auto",
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 max_features: Union[str, int, float] = "sqrt",
                 bootstrap: bool = True,
                 n_jobs: int = -1,
                 random_state: Optional[int] = 42,
                 **kwargs):
        """
        Initialize RandomForestWrapper.
        
        Args:
            task_type: "auto", "regression", or "classification"
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of the tree
            min_samples_split: Minimum number of samples required to split a node
            min_samples_leaf: Minimum number of samples required at each leaf node
            max_features: Number of features to consider when looking for the best split
            bootstrap: Whether bootstrap samples are used when building trees
            n_jobs: Number of jobs to run in parallel (-1 means using all processors)
            random_state: Random state for reproducibility
            **kwargs: Additional parameters for the random forest model
        """
        self.task_type = task_type.lower()
        self.model_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'min_samples_leaf': min_samples_leaf,
            'max_features': max_features,
            'bootstrap': bootstrap,
            'n_jobs': n_jobs,
            'random_state': random_state,
            **kwargs
        }
        
        self.model = None
        self.feature_names = None
        self.feature_importances = None
        self.permutation_importances = None
        self.is_fitted = False
        self.actual_task_type = None
        
        logger.info(f"Initialized RandomForestWrapper with task_type={task_type}, n_estimators={n_estimators}")
        
    def _detect_task_type(self, y: np.ndarray) -> str:
        """
        Automatically detect task type based on target variable.
        
        Args:
            y: Target variable
            
        Returns:
            Detected task type: "regression" or "classification"
        """
        if self.task_type != "auto":
            return self.task_type
            
        # Check if target is continuous or discrete
        unique_values = np.unique(y)
        
        # Check if target is string/categorical (classification)
        if y.dtype.kind in ['U', 'S', 'O']:  # Unicode, byte string, or object (typically string)
            detected_type = "classification"
        # Check if target has very few unique values and they are integers (classification)
        elif len(unique_values) <= 10:
            try:
                # Try to convert to int to check if they are integer values
                if np.all(unique_values == unique_values.astype(int)):
                    detected_type = "classification"
                else:
                    detected_type = "regression"
            except (ValueError, TypeError):
                # If conversion fails, treat as classification (categorical)
                detected_type = "classification"
        else:
            detected_type = "regression"
            
        logger.info(f"Auto-detected task type: {detected_type} (unique values: {len(unique_values)}, dtype: {y.dtype})")
        return detected_type
        
    def _initialize_model(self, task_type: str):
        """
        Initialize the appropriate sklearn model based on task type.
        
        Args:
            task_type: "regression" or "classification"
        """
        if task_type == "regression":
            self.model = RandomForestRegressor(**self.model_params)
        elif task_type == "classification":
            # For classification, adjust max_features default if needed
            if self.model_params.get('max_features') == 'sqrt':
                # sqrt is good for classification
                pass
            self.model = RandomForestClassifier(**self.model_params)
        else:
            raise ValueError(f"Unsupported task type: {task_type}")
            
        logger.info(f"Initialized {task_type} model with {self.model_params['n_estimators']} estimators")
        
    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: np.ndarray, 
            feature_names: Optional[List[str]] = None,
            compute_permutation_importance: bool = True) -> 'RandomForestWrapper':
        """
        Fit the random forest model.
        
        Args:
            X: Feature matrix
            y: Target vector
            feature_names: Optional feature names
            compute_permutation_importance: Whether to compute permutation importance
            
        Returns:
            Self for method chaining
        """
        try:
            # Convert to numpy array if pandas DataFrame
            if isinstance(X, pd.DataFrame):
                if feature_names is None:
                    feature_names = X.columns.tolist()
                X = X.values
                
            # Store feature names
            if feature_names is not None:
                self.feature_names = feature_names
            else:
                self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
                
            # Detect task type
            self.actual_task_type = self._detect_task_type(y)
            
            # Initialize appropriate model
            self._initialize_model(self.actual_task_type)
            
            # Fit the model
            logger.info(f"Training {self.actual_task_type} model with {X.shape[0]} samples and {X.shape[1]} features")
            self.model.fit(X, y)
            
            # Calculate feature importances
            self._calculate_feature_importances(X, y, compute_permutation_importance)
            
            self.is_fitted = True
            logger.info("Model training completed successfully")
            
            return self
            
        except Exception as e:
            logger.error(f"Error during model training: {str(e)}")
            raise
            
    def _calculate_feature_importances(self, X: np.ndarray, y: np.ndarray, 
                                     compute_permutation_importance: bool = True):
        """
        Calculate both tree-based and permutation feature importances.
        
        Args:
            X: Feature matrix
            y: Target vector
            compute_permutation_importance: Whether to compute permutation importance
        """
        # Tree-based feature importance (fast)
        self.feature_importances = {
            name: importance 
            for name, importance in zip(self.feature_names, self.model.feature_importances_)
        }
        
        # Permutation importance (more reliable but slower)
        if compute_permutation_importance:
            try:
                logger.info("Computing permutation importance...")
                perm_importance = permutation_importance(
                    self.model, X, y, 
                    n_repeats=5, 
                    random_state=self.model_params.get('random_state', 42),
                    n_jobs=1  # Use single job to avoid nested parallelism
                )
                
                self.permutation_importances = {
                    name: {
                        'importance_mean': float(mean),
                        'importance_std': float(std)
                    }
                    for name, mean, std in zip(
                        self.feature_names, 
                        perm_importance.importances_mean,
                        perm_importance.importances_std
                    )
                }
                logger.info("Permutation importance calculation completed")
                
            except Exception as e:
                logger.warning(f"Failed to compute permutation importance: {str(e)}")
                self.permutation_importances = None
                
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Prediction array
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
            
        # Convert to numpy array if pandas DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.values
            
        return self.model.predict(X)
        
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict class probabilities (only for classification).
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Class probability array
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
            
        if self.actual_task_type != "classification":
            raise ValueError("predict_proba is only available for classification tasks")
            
        # Convert to numpy array if pandas DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.values
            
        return self.model.predict_proba(X)
        
    def get_feature_importance(self, importance_type: str = "tree") -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Args:
            importance_type: "tree" for tree-based importance, 
                           "permutation" for permutation importance
                           
        Returns:
            Dictionary of feature names and their importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
            
        if importance_type == "tree":
            return self.feature_importances.copy()
        elif importance_type == "permutation":
            if self.permutation_importances is None:
                raise ValueError("Permutation importance not computed")
            return {
                name: data['importance_mean'] 
                for name, data in self.permutation_importances.items()
            }
        else:
            raise ValueError("importance_type must be 'tree' or 'permutation'")
            
    def get_feature_importance_detailed(self) -> Dict[str, Dict[str, float]]:
        """
        Get detailed feature importance with both tree-based and permutation scores.
        
        Returns:
            Dictionary with detailed importance information
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
            
        detailed_importance = {}
        
        for name in self.feature_names:
            detailed_importance[name] = {
                'tree_importance': self.feature_importances[name]
            }
            
            if self.permutation_importances is not None:
                perm_data = self.permutation_importances[name]
                detailed_importance[name].update({
                    'permutation_importance_mean': perm_data['importance_mean'],
                    'permutation_importance_std': perm_data['importance_std']
                })
                
        return detailed_importance
        
    def evaluate(self, X: Union[np.ndarray, pd.DataFrame], y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance on given data.
        
        Args:
            X: Feature matrix
            y_true: True target values
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
            
        y_pred = self.predict(X)
        
        if self.actual_task_type == "regression":
            metrics = {
                'mse': float(mean_squared_error(y_true, y_pred)),
                'mae': float(mean_absolute_error(y_true, y_pred)),
                'r2': float(r2_score(y_true, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred)))
            }
        else:  # classification
            # Handle different averaging strategies for multiclass
            n_classes = len(np.unique(y_true))
            average = 'binary' if n_classes == 2 else 'weighted'
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                metrics = {
                    'accuracy': float(accuracy_score(y_true, y_pred)),
                    'precision': float(precision_score(y_true, y_pred, average=average, zero_division=0)),
                    'recall': float(recall_score(y_true, y_pred, average=average, zero_division=0)),
                    'f1': float(f1_score(y_true, y_pred, average=average, zero_division=0))
                }
                
        return metrics
        
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_fitted:
            return {
                'is_fitted': False,
                'task_type': self.task_type,
                'model_params': self.model_params
            }
            
        info = {
            'is_fitted': True,
            'task_type': self.actual_task_type,
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'model_params': self.model_params,
            'n_estimators': self.model.n_estimators,
            'max_depth': self.model.max_depth,
            'min_samples_split': self.model.min_samples_split,
            'min_samples_leaf': self.model.min_samples_leaf,
            'max_features': self.model.max_features
        }
        
        if hasattr(self.model, 'classes_'):
            info['classes'] = self.model.classes_.tolist()
            info['n_classes'] = len(self.model.classes_)
            
        return info
        
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
            
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_importances': self.feature_importances,
            'permutation_importances': self.permutation_importances,
            'actual_task_type': self.actual_task_type,
            'model_params': self.model_params,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
        
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to load the model from
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.feature_importances = model_data['feature_importances']
        self.permutation_importances = model_data['permutation_importances']
        self.actual_task_type = model_data['actual_task_type']
        self.model_params = model_data['model_params']
        self.is_fitted = model_data['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")
        
    def get_tree_count(self) -> int:
        """Get the number of trees in the forest."""
        if not self.is_fitted:
            return 0
        return len(self.model.estimators_)
        
    def get_oob_score(self) -> Optional[float]:
        """
        Get out-of-bag score if bootstrap=True.
        
        Returns:
            OOB score or None if bootstrap=False
        """
        if not self.is_fitted:
            return None
            
        if hasattr(self.model, 'oob_score_'):
            return float(self.model.oob_score_)
        else:
            return None
            
    def cross_validate(self,
                      X: Union[np.ndarray, pd.DataFrame],
                      y: np.ndarray,
                      cv_folds: int = 5,
                      metrics: Optional[List[str]] = None,
                      stratify: bool = True,
                      return_train_score: bool = True,
                      random_state: Optional[int] = None,
                      save_data: bool = False,
                      output_dir: str = "cv_results",
                      data_name: str = "cv_data",
                      preprocessor: Optional[Any] = None,
                      feature_names: Optional[List[str]] = None,
                      original_X: Optional[pd.DataFrame] = None,
                      original_y: Optional[np.ndarray] = None,
                      original_feature_names: Optional[List[str]] = None,
                      original_target_name: Optional[str] = None,
                      task_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Cross-validate the model, allowing explicit task_type传递。
        """
        # 优先用外部传入的task_type
        if task_type is not None:
            use_task_type = task_type
        else:
            use_task_type = self.actual_task_type if self.is_fitted else self._detect_task_type(y)
        # Create a fresh model instance with current parameters for CV
        fresh_model = self._create_fresh_model(use_task_type)
        # Create cross-validation strategy
        cv_strategy = CrossValidationStrategy(
            cv_folds=cv_folds,
            random_state=random_state,
            stratify=stratify
        )
        # Perform cross-validation
        results = cv_strategy.cross_validate_model(
            estimator=fresh_model,
            X=X,
            y=y,
            task_type=use_task_type,
            metrics=metrics,
            return_train_score=return_train_score,
            save_data=save_data,
            output_dir=output_dir,
            data_name=data_name,
            preprocessor=preprocessor,
            feature_names=feature_names,
            original_X=original_X,
            original_y=original_y,
            original_feature_names=original_feature_names,
            original_target_name=original_target_name
        )
        return results
    
    def simple_cross_validate(self,
                            X: Union[np.ndarray, pd.DataFrame],
                            y: np.ndarray,
                            cv_folds: int = 5,
                            metric: str = 'default',
                            random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Simple cross-validation with a single metric.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            metric: Metric to evaluate ('default' uses MAE for regression, accuracy for classification)
            random_state: Random state for CV splitter
            
        Returns:
            Dictionary with cross-validation scores
        """
        # Use model's random state if not specified
        if random_state is None:
            random_state = self.model_params.get('random_state', 42)
            
        # Detect task type if model is not fitted
        task_type = self.actual_task_type if self.is_fitted else self._detect_task_type(y)
        
        # Create a fresh model instance
        fresh_model = self._create_fresh_model(task_type)
        
        # Create cross-validation strategy
        cv_strategy = CrossValidationStrategy(
            cv_folds=cv_folds,
            random_state=random_state
        )
        
        # Perform simple cross-validation
        results = cv_strategy.simple_cross_val_score(
            estimator=fresh_model,
            X=X,
            y=y,
            metric=metric,
            task_type=task_type
        )
        
        return results
    
    def _create_fresh_model(self, task_type: str):
        """
        Create a fresh model instance with current parameters.
        
        Args:
            task_type: "regression" or "classification"
            
        Returns:
            Fresh model instance
        """
        # Get the most up-to-date parameters
        current_params = self.get_params()
        
        # Remove task_type if present (it's not a sklearn parameter)
        current_params = {k: v for k, v in current_params.items() if k != 'task_type'}
        
        if task_type == "regression":
            return RandomForestRegressor(**current_params)
        elif task_type == "classification":
            return RandomForestClassifier(**current_params)
        else:
            raise ValueError(f"Unsupported task type: {task_type}")
    
    def get_supported_cv_metrics(self, task_type: Optional[str] = None) -> List[str]:
        """
        Get list of supported cross-validation metrics.
        
        Args:
            task_type: Optional task type. Uses fitted model's task type if None.
            
        Returns:
            List of supported metric names
        """
        if task_type is None:
            if not self.is_fitted:
                raise ValueError("Must specify task_type or fit model first")
            task_type = self.actual_task_type
            
        cv_strategy = CrossValidationStrategy()
        return cv_strategy.get_supported_metrics(task_type)
    
    def get_params(self) -> Dict[str, Any]:
        """
        Get current model parameters.
        
        Returns:
            Dictionary of current model parameters
        """
        if self.is_fitted and self.model is not None:
            # Return the actual fitted model's parameters
            return self.model.get_params()
        else:
            # Return the stored parameters
            return self.model_params.copy()
    
    def set_params(self, **params) -> 'RandomForestWrapper':
        """
        Set model parameters and update internal model_params.
        
        Args:
            **params: Parameters to set
            
        Returns:
            Self for method chaining
        """
        # Update internal model_params
        self.model_params.update(params)
        
        # If model is already fitted, update its parameters too
        if self.is_fitted and self.model is not None:
            self.model.set_params(**params)
            logger.info(f"Updated model parameters: {params}")
        
        return self
