"""
Gaussian Process Core Implementation

This module provides the GPWrapper class that encapsulates 
Gaussian Process algorithms with enhanced functionality for regression tasks.
"""

import logging
from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
import torch
from botorch.models import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.outcome import Standardize
from botorch import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood, SumMarginalLogLikelihood
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import json
import uuid
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# GP configuration
TKWARGS = {
    "dtype": torch.double,
    "device": torch.device("cpu"),
}


class GPWrapper:
    """
    Wrapper class for Gaussian Process algorithms with enhanced functionality.
    
    Supports both single-objective and multi-objective regression tasks with
    automatic feature scaling, cross-validation, and model persistence.
    """
    
    def __init__(self, 
                 device: str = "cpu",
                 dtype: torch.dtype = torch.double,
                 outcome_transform: bool = True,
                 scaling_method: str = "standard",
                 random_state: Optional[int] = 42,
                 **kwargs):
        """
        Initialize GPWrapper.
        
        Args:
            device: Device to use ("cpu" or "cuda")
            dtype: PyTorch data type (torch.double or torch.float)
            outcome_transform: Whether to apply outcome standardization
            scaling_method: Feature scaling method ("standard", "none")
            random_state: Random state for reproducibility
            **kwargs: Additional parameters for the GP model
        """
        self.device = torch.device(device)
        self.dtype = dtype
        self.outcome_transform = outcome_transform
        self.scaling_method = scaling_method
        self.random_state = random_state
        
        # GP configuration
        self.tkwargs = {
            "dtype": self.dtype,
            "device": self.device,
        }
        
        # Model state
        self.model = None
        self.mll = None
        self.scaler_X = None
        self.feature_names = None
        self.target_names = None
        self.target_dimension = None
        self.is_fitted = False
        
        # Training metadata
        self.training_metadata = {}
        
        logger.info(f"Initialized GPWrapper with device={device}, dtype={dtype}")
        
    def _detect_target_dimension(self, y: np.ndarray) -> int:
        """
        Detect target dimension based on target array shape.
        
        Args:
            y: Target array
            
        Returns:
            Number of target dimensions
        """
        if y.ndim == 1:
            return 1
        else:
            return y.shape[1]
            
    def _prepare_features(self, X: Union[np.ndarray, pd.DataFrame], 
                         feature_names: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare feature matrix and names.
        
        Args:
            X: Feature matrix
            feature_names: Optional feature names
            
        Returns:
            Tuple of (feature_array, feature_names)
        """
        # Convert to numpy array if pandas DataFrame
        if isinstance(X, pd.DataFrame):
            if feature_names is None:
                feature_names = X.columns.tolist()
            X_array = X.values.astype(np.float64)
        else:
            X_array = X.astype(np.float64)
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(X.shape[1])]
                
        return X_array, feature_names
        
    def _prepare_targets(self, y: np.ndarray, target_dimension: Optional[int] = None) -> Tuple[np.ndarray, List[str], int]:
        """
        Prepare target array and names.
        
        Args:
            y: Target array
            target_dimension: Optional target dimension override
            
        Returns:
            Tuple of (target_array, target_names, target_dimension)
        """
        # Ensure proper shape
        if y.ndim == 1:
            y = y.reshape(-1, 1)
            
        y_array = y.astype(np.float64)
        
        # Determine target dimension
        if target_dimension is None:
            target_dimension = self._detect_target_dimension(y_array)
        else:
            if target_dimension > y_array.shape[1]:
                raise ValueError(f"target_dimension {target_dimension} exceeds available targets {y_array.shape[1]}")
            # Take last target_dimension columns
            y_array = y_array[:, -target_dimension:]
            
        # Generate target names
        target_names = [f"target_{i}" for i in range(target_dimension)]
        
        return y_array, target_names, target_dimension
        
    def _scale_features(self, X: np.ndarray, fit_scaler: bool = True) -> np.ndarray:
        """
        Scale features if scaling is enabled.
        
        Args:
            X: Feature matrix
            fit_scaler: Whether to fit the scaler (True for training, False for prediction)
            
        Returns:
            Scaled feature matrix
        """
        if self.scaling_method == "standard":
            if fit_scaler:
                self.scaler_X = StandardScaler()
                X_scaled = self.scaler_X.fit_transform(X)
                logger.info("Applied StandardScaler to features")
            else:
                if self.scaler_X is None:
                    raise ValueError("Scaler not fitted. Call fit() first.")
                X_scaled = self.scaler_X.transform(X)
        else:
            X_scaled = X
            logger.info("No feature scaling applied")
            
        return X_scaled
        
    def _build_model(self, train_X: torch.Tensor, train_Y: torch.Tensor) -> Tuple[Any, Any]:
        """
        Build GP model and marginal log likelihood.
        
        Args:
            train_X: Training features tensor
            train_Y: Training targets tensor
            
        Returns:
            Tuple of (model, mll)
        """
        if self.target_dimension == 1:
            if self.outcome_transform:
                model = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=1))
            else:
                model = SingleTaskGP(train_X, train_Y)
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            logger.info("Created single-objective GP model")
        else:
            models = []
            for i in range(self.target_dimension):
                if self.outcome_transform:
                    models.append(
                        SingleTaskGP(
                            train_X, train_Y[..., i:i+1], outcome_transform=Standardize(m=1)
                        )
                    )
                else:
                    models.append(SingleTaskGP(train_X, train_Y[..., i:i+1]))
            model = ModelListGP(*models)
            mll = SumMarginalLogLikelihood(model.likelihood, model)
            logger.info(f"Created multi-objective GP model with {self.target_dimension} targets")
            
        return model, mll
    
    def _extract_hyperparameters(self) -> Dict[str, Any]:
        """
        Extract hyperparameters from the trained GP model.
        
        Returns:
            Dictionary containing the optimal hyperparameters
        """
        if not self.is_fitted or self.model is None:
            logger.warning("Model is not fitted, cannot extract hyperparameters")
            return {}
        
        try:
            hyperparams = {}
            
            if self.target_dimension == 1:
                # Single-task GP
                hyperparams = self._extract_single_gp_params(self.model)
            else:
                # Multi-task GP (ModelListGP)
                hyperparams = self._extract_multi_gp_params(self.model)
            
            # Add general model information
            hyperparams['target_dimension'] = self.target_dimension
            hyperparams['outcome_transform'] = self.outcome_transform
            hyperparams['n_parameters'] = sum(len(v) if isinstance(v, (list, tuple)) else 1 for v in hyperparams.values())
            print(">>>>>> _extract_hyperparameters")
            print("hyperparams", hyperparams)
            logger.info(f"成功提取GP模型超参数，共{hyperparams['n_parameters']}个参数")

            return hyperparams
            
        except Exception as e:
            logger.error(f"提取GP超参数时出错: {str(e)}")
            return {'error': str(e)}
    
    def _extract_single_gp_params(self, model) -> Dict[str, Any]:
        """Extract hyperparameters from a single-task GP model."""
        params = {}
        
        try:
            # 1. 核函数参数 (Kernel parameters)
            if hasattr(model, 'covar_module'):
                covar_module = model.covar_module
                
                # 长度尺度 (Lengthscales)
                if hasattr(covar_module, 'base_kernel') and hasattr(covar_module.base_kernel, 'lengthscale'):
                    lengthscales = covar_module.base_kernel.lengthscale.detach().cpu().numpy()
                    if lengthscales.ndim > 0:
                        params['lengthscales'] = lengthscales.tolist()
                    else:
                        params['lengthscales'] = [float(lengthscales)]
                elif hasattr(covar_module, 'lengthscale'):
                    lengthscales = covar_module.lengthscale.detach().cpu().numpy()
                    if lengthscales.ndim > 0:
                        params['lengthscales'] = lengthscales.tolist()
                    else:
                        params['lengthscales'] = [float(lengthscales)]
                
                # 输出尺度 (Output scale)
                if hasattr(covar_module, 'outputscale'):
                    outputscale = covar_module.outputscale.detach().cpu().numpy()
                    params['outputscale'] = float(outputscale)
                
                # 核函数类型
                params['kernel_type'] = str(type(covar_module).__name__)
                
            # 2. 噪声方差 (Noise variance)
            if hasattr(model, 'likelihood') and hasattr(model.likelihood, 'noise'):
                noise = model.likelihood.noise.detach().cpu().numpy()
                params['noise_variance'] = float(noise)
            
            # 3. 均值函数参数 (Mean function parameters)
            if hasattr(model, 'mean_module'):
                if hasattr(model.mean_module, 'constant'):
                    mean_constant = model.mean_module.constant.detach().cpu().numpy()
                    params['mean_constant'] = float(mean_constant)
                params['mean_type'] = str(type(model.mean_module).__name__)
            
            # 4. 变换参数 (Transform parameters)
            if hasattr(model, 'outcome_transform') and model.outcome_transform is not None:
                if hasattr(model.outcome_transform, 'means'):
                    outcome_means = model.outcome_transform.means.detach().cpu().numpy()
                    params['outcome_means'] = outcome_means.tolist()
                if hasattr(model.outcome_transform, 'stdvs'):
                    outcome_stdvs = model.outcome_transform.stdvs.detach().cpu().numpy()
                    params['outcome_stdvs'] = outcome_stdvs.tolist()
            
        except Exception as e:
            logger.warning(f"提取单任务GP参数时出现部分错误: {e}")
            params['extraction_warning'] = str(e)
        
        return params
    
    def _extract_multi_gp_params(self, model) -> Dict[str, Any]:
        """Extract hyperparameters from a multi-task GP model (ModelListGP)."""
        params = {}
        
        try:
            if hasattr(model, 'models'):
                params['n_models'] = len(model.models)
                params['models'] = []
                
                for i, sub_model in enumerate(model.models):
                    sub_params = self._extract_single_gp_params(sub_model)
                    sub_params['model_index'] = i
                    params['models'].append(sub_params)
                    
                # 统计信息
                all_lengthscales = []
                all_outputscales = []
                all_noise_vars = []
                
                for model_params in params['models']:
                    if 'lengthscales' in model_params:
                        all_lengthscales.extend(model_params['lengthscales'])
                    if 'outputscale' in model_params:
                        all_outputscales.append(model_params['outputscale'])
                    if 'noise_variance' in model_params:
                        all_noise_vars.append(model_params['noise_variance'])
                
                # 添加统计摘要
                if all_lengthscales:
                    params['lengthscales_summary'] = {
                        'mean': float(np.mean(all_lengthscales)),
                        'std': float(np.std(all_lengthscales)),
                        'min': float(np.min(all_lengthscales)),
                        'max': float(np.max(all_lengthscales))
                    }
                
                if all_outputscales:
                    params['outputscales_summary'] = {
                        'mean': float(np.mean(all_outputscales)),
                        'std': float(np.std(all_outputscales)),
                        'min': float(np.min(all_outputscales)),
                        'max': float(np.max(all_outputscales))
                    }
                
                if all_noise_vars:
                    params['noise_variances_summary'] = {
                        'mean': float(np.mean(all_noise_vars)),
                        'std': float(np.std(all_noise_vars)),
                        'min': float(np.min(all_noise_vars)),
                        'max': float(np.max(all_noise_vars))
                    }
        
        except Exception as e:
            logger.warning(f"提取多任务GP参数时出现错误: {e}")
            params['extraction_error'] = str(e)
        
        return params
        
    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: np.ndarray,
            target_dimension: Optional[int] = None,
            feature_names: Optional[List[str]] = None,
            target_names: Optional[List[str]] = None) -> 'GPWrapper':
        """
        Fit the Gaussian Process model.
        
        Args:
            X: Feature matrix
            y: Target vector/matrix
            target_dimension: Number of target dimensions (if None, auto-detect)
            feature_names: Optional feature names
            target_names: Optional target names
            
        Returns:
            Self for method chaining
        """
        try:
            start_time = datetime.now()
            
            # Prepare features
            X_array, self.feature_names = self._prepare_features(X, feature_names)
            
            # Prepare targets
            y_array, auto_target_names, self.target_dimension = self._prepare_targets(y, target_dimension)
            
            # Use provided target names or auto-generated ones
            if target_names is not None and len(target_names) == self.target_dimension:
                self.target_names = target_names
            else:
                self.target_names = auto_target_names
            
            logger.info(f"GP Training - X shape: {X_array.shape}, y shape: {y_array.shape}")
            logger.info(f"Feature names: {self.feature_names}")
            logger.info(f"Target names: {self.target_names}")
            
            # Scale features
            X_scaled = self._scale_features(X_array, fit_scaler=True)
            
            # Convert to PyTorch tensors
            train_X = torch.tensor(X_scaled, **self.tkwargs)
            train_Y = torch.tensor(y_array, **self.tkwargs)
            
            # Build and fit model
            self.model, self.mll = self._build_model(train_X, train_Y)
            
            logger.info("Fitting GP model...")
            fit_gpytorch_mll(self.mll)
            self.model.eval()
            
            # Store training metadata
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Set fitted flag first so _extract_hyperparameters() works
            self.is_fitted = True
            
            # Extract best hyperparameters after training
            self.best_params = self._extract_hyperparameters()
            
            self.training_metadata = {
                'training_time_seconds': training_time,
                'data_shape': {
                    'n_samples': X_array.shape[0],
                    'n_features': X_array.shape[1],
                    'n_targets': self.target_dimension
                },
                'scaling_method': self.scaling_method,
                'outcome_transform': self.outcome_transform,
                'device': str(self.device),
                'dtype': str(self.dtype),
                'feature_names': self.feature_names,
                'target_names': self.target_names,
                'fitted_at': datetime.now().isoformat(),
                'best_hyperparameters': self.best_params  # 添加最佳超参数到元数据中
            }
            logger.info(f"GP model training completed in {training_time:.2f} seconds")
            logger.info(f"Best hyperparameters: {self.best_params}")
            
            return self
            
        except Exception as e:
            logger.error(f"Error during GP model training: {str(e)}")
            raise
            
    def predict(self, X: Union[np.ndarray, pd.DataFrame], 
                return_std: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Make predictions using the trained GP model.
        
        Args:
            X: Feature matrix for prediction
            return_std: Whether to return prediction uncertainty
            
        Returns:
            Predictions array, or tuple of (predictions, std) if return_std=True
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
            
        # Prepare features
        X_array, _ = self._prepare_features(X)
        
        # Scale features
        X_scaled = self._scale_features(X_array, fit_scaler=False)
        
        # Convert to tensor
        test_X = torch.tensor(X_scaled, **self.tkwargs)
        
        # Make predictions
        self.model.eval()
        with torch.no_grad():
            posterior = self.model.posterior(test_X)
            pred_mean = posterior.mean
            
            if pred_mean.dim() == 3:  # Multi-output case
                pred_mean = pred_mean.squeeze(-1)
                
            predictions = pred_mean.detach().cpu().numpy()
            
            if return_std:
                pred_var = posterior.variance
                if pred_var.dim() == 3:  # Multi-output case
                    pred_var = pred_var.squeeze(-1)
                std = torch.sqrt(pred_var).detach().cpu().numpy()
                return predictions, std
            else:
                return predictions
                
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
        
        # Ensure y_true has the same shape as predictions
        if y_true.ndim == 1 and self.target_dimension == 1:
            y_true = y_true.reshape(-1, 1)
        elif y_true.ndim == 1 and self.target_dimension > 1:
            raise ValueError("y_true must be 2D for multi-target prediction")
            
        # Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        metrics = {
            'MSE': float(mse),
            'MAE': float(mae),
            'R2': float(r2),
            'RMSE': float(rmse)
        }
        
        return metrics
        
    def cross_validate(self, 
                      X: Union[np.ndarray, pd.DataFrame],
                      y: np.ndarray,
                      cv_folds: int = 5,
                      metrics: Optional[List[str]] = None,
                      return_train_score: bool = True,
                      random_state: Optional[int] = None,
                      save_data: bool = True,
                      output_dir: str = "cv_results",
                      data_name: str = "cv_data",
                      preprocessor: Optional[Any] = None,
                      feature_names: Optional[List[str]] = None,
                      original_X: Optional[pd.DataFrame] = None,
                      original_y: Optional[np.ndarray] = None,
                      original_feature_names: Optional[List[str]] = None,
                      original_target_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform cross-validation evaluation using CrossValidationStrategy.
        
        Args:
            X: Feature matrix (should already be preprocessed)
            y: Target vector/matrix (should already be preprocessed)
            cv_folds: Number of CV folds
            target_dimension: Number of target dimensions (if None, auto-detect)
            
        Returns:
            Cross-validation results compatible with CrossValidationStrategy format
        """
        from .cross_validation import CrossValidationStrategy
        print("*"*100)
        print(">>> GPWrapper.cross_validate")
        print("output_dir", output_dir)
        # Create cross-validation strategy
        cv_strategy = CrossValidationStrategy(
            cv_folds=cv_folds,
            random_state=self.random_state,
            stratify=False,  # GP is regression
        )
        
        # Perform cross-validation using the unified strategy
        results = cv_strategy.cross_validate_model(
            estimator=self,
            X=X,
            y=y,
            task_type="regression",  # GP is always regression
            metrics=['MAE', 'MSE', 'R2', 'RMSE'],
            return_train_score=True,
            save_data=save_data,  # Default to not saving data in wrapper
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
        
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_fitted:
            return {
                'is_fitted': False,
                'device': str(self.device),
                'dtype': str(self.dtype),
                'scaling_method': self.scaling_method,
                'outcome_transform': self.outcome_transform
            }
            
        info = {
            'is_fitted': True,
            'target_dimension': self.target_dimension,
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'target_names': self.target_names,
            'device': str(self.device),
            'dtype': str(self.dtype),
            'scaling_method': self.scaling_method,
            'outcome_transform': self.outcome_transform,
            **self.training_metadata
        }
        
        # Add model-specific info
        if hasattr(self.model, 'covar_module'):
            info['kernel'] = str(self.model.covar_module)
        else:
            info['kernel'] = 'Multi-task GP'
            
        return info
        
    def save_model(self, model_path: Union[str, Path], save_metadata: bool = True) -> None:
        """
        Save the trained GP model.
        
        Args:
            model_path: Path to save the model
            save_metadata: Whether to save additional metadata
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
            
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(self.model.state_dict(), model_path)
        
        # Save scaler if used
        if self.scaler_X is not None:
            scaler_path = model_path.parent / f"{model_path.stem}_scaler.joblib"
            joblib.dump(self.scaler_X, scaler_path)
        
        # Save metadata
        if save_metadata:
            metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
            metadata = {
                'model_type': 'gaussian_process',
                'target_dimension': self.target_dimension,
                'feature_names': self.feature_names,
                'target_names': self.target_names,
                'scaling_method': self.scaling_method,
                'outcome_transform': self.outcome_transform,
                'device': str(self.device),
                'dtype': str(self.dtype),
                **self.training_metadata
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
                
        logger.info(f"GP model saved to {model_path}")
        
    def load_model(self, model_path: Union[str, Path]) -> 'GPWrapper':
        """
        Load a trained GP model.
        
        Args:
            model_path: Path to load the model from
            
        Returns:
            Self for method chaining
        """
        model_path = Path(model_path)
        
        # Load metadata
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                
            self.target_dimension = metadata['target_dimension']
            self.feature_names = metadata['feature_names']
            self.target_names = metadata['target_names']
            self.scaling_method = metadata['scaling_method']
            self.outcome_transform = metadata['outcome_transform']
            self.device = torch.device(metadata['device'])
            self.dtype = getattr(torch, metadata['dtype'].split('.')[-1])
            self.training_metadata = {k: v for k, v in metadata.items() 
                                    if k not in ['model_type', 'target_dimension', 'feature_names', 
                                               'target_names', 'scaling_method', 'outcome_transform', 
                                               'device', 'dtype']}
        else:
            logger.warning("Metadata file not found. Some model information may be incomplete.")
            
        # Update tkwargs
        self.tkwargs = {
            "dtype": self.dtype,
            "device": self.device,
        }
        
        # Load scaler if exists
        scaler_path = model_path.parent / f"{model_path.stem}_scaler.joblib"
        if scaler_path.exists():
            self.scaler_X = joblib.load(scaler_path)
            
        # Note: Model architecture needs to be recreated before loading state dict
        # This requires the original training data structure or separate architecture saving
        logger.warning("Model state dict loaded. Call fit() with dummy data to recreate architecture, then load state dict manually.")
        
        self.is_fitted = True
        logger.info(f"GP model loaded from {model_path}")
        
        return self
        
    def generate_performance_summary(self, cv_results: Optional[Dict[str, Any]] = None) -> str:
        """
        Generate a human-readable performance summary.
        
        Args:
            cv_results: Optional cross-validation results
            
        Returns:
            Performance summary string
        """
        if not self.is_fitted:
            return "Model not fitted yet"
            
        if cv_results is not None and 'test_scores' in cv_results:
            test_scores = cv_results['test_scores']
            cv_folds = cv_results.get('cv_folds', 5)
            
            if 'R2' in test_scores and test_scores['R2'].get('mean') is not None:
                r2_mean = test_scores['R2']['mean']
                r2_std = test_scores['R2'].get('std', 0)
                summary = f"Gaussian Process regression achieved R² of {r2_mean:.3f}±{r2_std:.3f}"
                
                if 'MAE' in test_scores and test_scores['MAE'].get('mean') is not None:
                    mae_mean = test_scores['MAE']['mean']
                    summary += f" with MAE of {mae_mean:.3f}"
            elif 'MAE' in test_scores and test_scores['MAE'].get('mean') is not None:
                mae_mean = test_scores['MAE']['mean']
                mae_std = test_scores['MAE'].get('std', 0)
                summary = f"Gaussian Process regression achieved MAE of {mae_mean:.3f}±{mae_std:.3f}"
            else:
                summary = "Gaussian Process regression training completed"
            
            if self.target_dimension > 1:
                summary += f" (multi-objective with {self.target_dimension} targets)"
            
            summary += f" ({cv_folds}-fold CV)"
        else:
            summary = "Gaussian Process regression training completed"
            if self.target_dimension > 1:
                summary += f" (multi-objective with {self.target_dimension} targets)"
                
        return summary 