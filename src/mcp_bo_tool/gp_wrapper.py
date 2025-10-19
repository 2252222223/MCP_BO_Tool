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
                model = SingleTaskGP(train_X, train_Y)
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
                            train_X, train_Y[..., i:i+1]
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
    
    def posterior(self, X: Union[np.ndarray, pd.DataFrame]):
        """
        Get the posterior distribution for predictions.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Posterior distribution object
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting posterior")
            
        # Prepare features (same as predict method)
        X_array, _ = self._prepare_features(X)
        
        # Scale features
        X_scaled = self._scale_features(X_array, fit_scaler=False)
        
        # Convert to tensor
        test_X = torch.tensor(X_scaled, **self.tkwargs)
        
        # Get posterior
        self.model.eval()
        return self.model.posterior(test_X)
                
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
        Save the trained GP model using safe parameter-only approach.
        
        Args:
            model_path: Path to save the model
            save_metadata: Whether to save additional metadata
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
            
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 收集足够的架构信息，无需训练数据就能重建模型
        architecture_info = {
            'model_class': type(self.model).__name__,
            'target_dimension': self.target_dimension,
            'feature_names': self.feature_names,
            'target_names': self.target_names,
            'scaling_method': self.scaling_method,
            'outcome_transform': self.outcome_transform,
            'device': str(self.device),
            'dtype': str(self.dtype),
        }
        
        # 从特征名称推断输入维度
        if self.feature_names:
            architecture_info['input_dim'] = len(self.feature_names)
        
        # 对于ModelListGP，保存每个子模型的信息
        if hasattr(self.model, 'models') and self.model.models:
            architecture_info['is_multi_output'] = True
            architecture_info['num_models'] = len(self.model.models)
            architecture_info['sub_models_info'] = []
            
            for i, sub_model in enumerate(self.model.models):
                sub_info = {
                    'index': i,
                    'model_class': type(sub_model).__name__,
                    'likelihood_class': type(sub_model.likelihood).__name__ if hasattr(sub_model, 'likelihood') else None
                }
                if hasattr(sub_model, 'train_inputs') and sub_model.train_inputs:
                    sub_info['input_dim'] = sub_model.train_inputs[0].shape[1]
                architecture_info['sub_models_info'].append(sub_info)
        else:
            architecture_info['is_multi_output'] = False
            # 单一模型的似然函数信息
            if hasattr(self.model, 'likelihood'):
                architecture_info['likelihood_class'] = type(self.model.likelihood).__name__
        
        # 保存核函数信息
        if hasattr(self.model, 'covar_module'):
            architecture_info['covar_module_class'] = type(self.model.covar_module).__name__
        
        # 安全的保存方式：只保存参数和架构信息
        save_data = {
            'model_state_dict': self.model.state_dict() if self.model else None,
            'likelihood_state_dict': None,
            'mll_state_dict': self.mll.state_dict() if self.mll else None,
            
            # 详细的架构信息
            'model_architecture': architecture_info,
            
            # 保存训练数据（GP模型需要）
            'training_data': {},
            
            # 保存训练配置
            'training_config': {
                'num_epochs': self.training_metadata.get('num_epochs', 100),
                'learning_rate': self.training_metadata.get('learning_rate', 0.1),
                'convergence_threshold': self.training_metadata.get('convergence_threshold', 1e-6),
            },
            
            # 版本信息
            'save_format_version': '2.1_safe_improved',
            'pytorch_version': str(torch.__version__),
        }
        
        # 保存训练数据
        if hasattr(self.model, 'train_inputs') and self.model.train_inputs:
            # self.model.train_inputs 是一个元组: (tensor[N, D],) 对于单输出模型
            # 或者对于多输出ModelListGP，每个子模型都有相同的结构
            # 我们需要保存这个元组，其中包含训练输入tensor

            if hasattr(self.model, 'models') and self.model.models:
                # 多输出模型 (ModelListGP): 每个子模型有自己的train_inputs
                # 但它们都共享相同的输入数据，所以只保存第一个
                save_data['training_data']['train_inputs'] = [
                    tuple(tensor.detach().cpu() for tensor in self.model.models[0].train_inputs)
                ]
            else:
                # 单输出模型: 直接保存train_inputs元组
                save_data['training_data']['train_inputs'] = [
                    tuple(tensor.detach().cpu() for tensor in self.model.train_inputs)
                ]
        
        if hasattr(self.model, 'train_targets') and self.model.train_targets is not None:
            # 处理train_targets
            # 对于单输出模型：train_targets 是一个1D tensor
            # 对于多输出ModelListGP：每个子模型有自己的train_targets

            if hasattr(self.model, 'models') and self.model.models:
                # 多输出模型: 收集每个子模型的train_targets
                save_data['training_data']['train_targets'] = [
                    sub_model.train_targets.detach().cpu() for sub_model in self.model.models
                ]
            else:
                # 单输出模型
                save_data['training_data']['train_targets'] = self.model.train_targets.detach().cpu()
        
        # 对于多输出模型，保存每个子模型的likelihood状态
        if hasattr(self.model, 'models') and self.model.models:
            save_data['sub_models_likelihood_state_dicts'] = []
            for sub_model in self.model.models:
                if hasattr(sub_model, 'likelihood'):
                    save_data['sub_models_likelihood_state_dicts'].append(sub_model.likelihood.state_dict())
                else:
                    save_data['sub_models_likelihood_state_dicts'].append(None)
        else:
            # 单一模型的likelihood
            if hasattr(self.model, 'likelihood'):
                save_data['likelihood_state_dict'] = self.model.likelihood.state_dict()
        
        # 使用安全的torch.save，只保存参数
        torch.save(save_data, model_path)
        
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
                'is_fitted': self.is_fitted,
                'save_format': 'safe_parameters_only_v2.1',
                **self.training_metadata
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
                
        logger.info(f"GP model parameters safely saved to {model_path} (format v2.1)")
        
    def load_model(self, model_path: Union[str, Path]) -> 'GPWrapper':
        """
        Load a trained GP model using safe parameter-only approach.
        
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
            self.is_fitted = metadata.get('is_fitted', True)
            self.training_metadata = {k: v for k, v in metadata.items() 
                                    if k not in ['model_type', 'target_dimension', 'feature_names', 
                                               'target_names', 'scaling_method', 'outcome_transform', 
                                               'device', 'dtype', 'is_fitted', 'save_format']}
        else:
            logger.warning("Metadata file not found. Some model information may be incomplete.")
            
        # Update tkwargs
        self.tkwargs = {
            "dtype": self.dtype,
            "device": self.device,
        }
        print("*"*100)
        
        # Load scaler if exists
        scaler_path = model_path.parent / f"{model_path.stem}_scaler.joblib"
        if scaler_path.exists():
            self.scaler_X = joblib.load(scaler_path)
            
        # Load model parameters
        if model_path.exists():
            try:
                # 使用安全的加载方式
                try:
                    # 首先尝试最安全的方式
                    saved_data = torch.load(model_path, map_location=self.device, weights_only=True)
                    
                except Exception as e:
                    logger.warning(f"Weights-only loading failed: {e}")
                    logger.info("Falling back to standard loading (less secure but compatible)")
                    # 回退到标准加载方式
                    saved_data = torch.load(model_path, map_location=self.device, weights_only=False)
                    
                    # 添加基本的安全验证：确保这是我们期望的数据格式
                    if not isinstance(saved_data, dict):
                        raise ValueError("Loaded data is not in expected dictionary format")
                    
                    # 验证关键字段
                    expected_keys = ['save_format_version', 'model_architecture']
                    if not any(key in saved_data for key in expected_keys):
                        logger.warning("Loaded data does not contain expected safety markers")

                # 检查保存格式
                if isinstance(saved_data, dict) and 'save_format_version' in saved_data and 'safe_improved' in saved_data['save_format_version']:
                    # 新的安全格式v2.1：直接从架构信息重建模型
                    logger.info(f"Loading model using safe format: {saved_data['save_format_version']}")
                    
                    # 从架构信息重建模型
                    architecture = saved_data['model_architecture']
                    training_data = saved_data.get('training_data', {})
                    self._reconstruct_model_from_architecture(architecture, training_data)
                    
                    # 加载保存的参数
                    if 'model_state_dict' in saved_data and saved_data['model_state_dict']:
                        self.model.load_state_dict(saved_data['model_state_dict'])
                        
                    # 加载likelihood参数
                    if architecture.get('is_multi_output', False):
                        # 多输出模型：加载每个子模型的likelihood
                        if 'sub_models_likelihood_state_dicts' in saved_data and hasattr(self.model, 'models'):
                            try:
                                sub_models = self.model.models
                                for i, likelihood_state in enumerate(saved_data['sub_models_likelihood_state_dicts']):
                                    if likelihood_state and i < len(sub_models) and hasattr(sub_models[i], 'likelihood'):
                                        sub_models[i].likelihood.load_state_dict(likelihood_state)
                            except (AttributeError, IndexError, TypeError) as e:
                                logger.warning(f"Could not load sub-model likelihood states: {e}")
                    else:
                        # 单输出模型：加载likelihood
                        if 'likelihood_state_dict' in saved_data and saved_data['likelihood_state_dict']:
                            if hasattr(self.model, 'likelihood'):
                                self.model.likelihood.load_state_dict(saved_data['likelihood_state_dict'])
                    
                    # 加载MLL参数
                    if 'mll_state_dict' in saved_data and saved_data['mll_state_dict'] and self.mll:
                        self.mll.load_state_dict(saved_data['mll_state_dict'])
                        
                    self.model.eval()
                    logger.info("Model successfully reconstructed and parameters loaded")
                    
                elif isinstance(saved_data, dict) and 'save_format_version' in saved_data and saved_data['save_format_version'] == '2.0_safe':
                    # 旧的v2.0安全格式：需要训练数据来初始化
                    logger.info("Loading model using old safe parameter-only format (requires training data)")
                    
                    # 从保存的架构信息重新创建模型
                    architecture = saved_data['model_architecture']
                    
                    # 这里需要训练数据来重新创建模型架构
                    # 为了安全加载，我们创建一个延迟初始化的包装器
                    class SafeLoadedGPModel:
                        def __init__(self, saved_data, wrapper):
                            self.saved_data = saved_data
                            self.wrapper = wrapper
                            self._initialized = False
                            self._model = None
                            
                        def _initialize_from_data(self, X, y):
                            """使用训练数据初始化模型架构"""
                            if self._initialized:
                                return
                                
                            # 重新创建模型架构
                            self.wrapper._create_model_architecture(X, y)
                            
                            # 加载保存的参数
                            if 'model_state_dict' in self.saved_data and self.saved_data['model_state_dict']:
                                self.wrapper.model.load_state_dict(self.saved_data['model_state_dict'])
                                
                            if hasattr(self.wrapper.model, 'likelihood') and 'likelihood_state_dict' in self.saved_data and self.saved_data['likelihood_state_dict']:
                                self.wrapper.model.likelihood.load_state_dict(self.saved_data['likelihood_state_dict'])
                                
                            if self.wrapper.mll and 'mll_state_dict' in self.saved_data and self.saved_data['mll_state_dict']:
                                self.wrapper.mll.load_state_dict(self.saved_data['mll_state_dict'])
                                
                            self.wrapper.model.eval()
                            self._initialized = True
                            logger.info("Model architecture successfully reconstructed and parameters loaded")
                            
                        def predict(self, X, return_std=False):
                            if not self._initialized:
                                raise ValueError(
                                    "Model loaded from old safe format requires initialization. "
                                    "Please call wrapper.initialize_loaded_model(X_train, y_train) first."
                                )
                            return self.wrapper.predict(X, return_std=return_std)
                            
                        def posterior(self, X):
                            if not self._initialized:
                                raise ValueError(
                                    "Model loaded from old safe format requires initialization. "
                                    "Please call wrapper.initialize_loaded_model(X_train, y_train) first."
                                )
                            return self.wrapper.model.posterior(X)
                            
                        def eval(self):
                            return self
                            
                        def __getattr__(self, name):
                            if not self._initialized:
                                raise ValueError(
                                    "Model loaded from old safe format requires initialization. "
                                    "Please call wrapper.initialize_loaded_model(X_train, y_train) first."
                                )
                            return getattr(self.wrapper.model, name)
                    
                    self.model = SafeLoadedGPModel(saved_data, self)
                    self._safe_loaded_data = saved_data
                    
                elif isinstance(saved_data, dict) and 'model' in saved_data:
                    
                    # 旧的不安全格式 - 为了向后兼容
                    logger.warning("Loading model using old unsafe format. Consider retraining with new safe format.")
                    self.model = saved_data['model']
                    self.mll = saved_data.get('mll')
                    if self.model:
                        self.model.eval()
                        
                elif hasattr(saved_data, 'eval'):
                    
                    # 直接的模型对象
                    logger.warning("Loading direct model object. Consider retraining with new safe format.")
                    self.model = saved_data
                    self.model.eval()
                    
                else:
                    
                    # 更老的格式 - state_dict only
                    logger.warning("Loaded old format (state_dict only). Model reconstruction needed.")
                    self._saved_state_dict = saved_data
                    
                    class IncompleteModel:
                        def __init__(self, state_dict, wrapper):
                            self.state_dict = state_dict
                            self.wrapper = wrapper
                            
                        def predict(self, X, return_std=False):
                            raise ValueError(
                                "GP model loaded from old state_dict format. "
                                "Please retrain the model to save complete state, "
                                "or call wrapper.reconstruct_from_training_data(X, y) first."
                            )
                            
                        def posterior(self, X):
                            raise ValueError(
                                "GP model loaded from old state_dict format. "
                                "Please retrain the model to save complete state."
                            )
                            
                        def eval(self):
                            return self
                            
                    self.model = IncompleteModel(saved_data, self)
                    
            except Exception as e:
                logger.error(f"Failed to load GP model: {e}")
                self.model = None
                self.is_fitted = False
                raise
                
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        logger.info(f"GP model loaded from {model_path}")
        return self
    
    def _reconstruct_model_from_architecture(self, architecture: Dict[str, Any], training_data: Dict[str, Any] = None) -> None:
        """
        从架构信息重建模型（使用保存的训练数据）
        
        Args:
            architecture: 保存的架构信息字典
            training_data: 保存的训练数据字典
        """
        # 更新wrapper的属性
        self.target_dimension = architecture['target_dimension']
        self.feature_names = architecture['feature_names']
        self.target_names = architecture['target_names']
        self.scaling_method = architecture['scaling_method']
        self.outcome_transform = architecture['outcome_transform']
        self.device = torch.device(architecture['device'])
        self.dtype = getattr(torch, architecture['dtype'].split('.')[-1])
        
        # 更新tkwargs
        self.tkwargs = {
            "dtype": self.dtype,
            "device": self.device,
        }

        # 使用保存的训练数据或创建虚拟数据
        if training_data and 'train_inputs' in training_data and 'train_targets' in training_data:
            # 使用真实的训练数据
            # 处理train_inputs：检查保存的格式
            train_inputs_raw = training_data['train_inputs']

            # train_inputs的格式取决于模型类型和保存方式：
            # 新格式（v2.1正确）：
            #   单输出: [(tensor[N,D],)] - 列表包含一个元组，元组包含一个2D tensor
            #   多输出: [(tensor[N,D],), (tensor[N,D],), ...] - 列表包含多个元组，每个元组包含一个2D tensor
            # 旧格式（有bug）：
            #   单输出: [[tensor[D], tensor[D], ...]] - 列表包含一个列表，列表包含N个1D tensor

            if isinstance(train_inputs_raw, list) and len(train_inputs_raw) > 0:
                # 取第一个元素（所有子模型共享相同的输入）
                first_element = train_inputs_raw[0]

                # 检查是新格式（元组）还是旧格式（列表）
                if isinstance(first_element, tuple) and len(first_element) > 0:
                    # 新格式：元组包含tensor
                    train_X = first_element[0].to(**self.tkwargs)
                    if len(first_element) > 1:
                        logger.warning(f"Multiple input tensors in tuple, using only the first one")
                elif isinstance(first_element, list) and len(first_element) > 0:
                    # 旧格式（有bug）：列表包含多个1D tensor，需要堆叠
                    # 检查第一个元素是否是1D tensor
                    if torch.is_tensor(first_element[0]) and first_element[0].ndim == 1:
                        logger.warning("Detected old buggy format with 1D tensors, stacking them into 2D")
                        train_X = torch.stack(first_element).to(**self.tkwargs)
                    else:
                        # 如果是2D tensor，直接使用第一个
                        train_X = first_element[0].to(**self.tkwargs)
                elif torch.is_tensor(first_element):
                    # 直接是tensor
                    train_X = first_element.to(**self.tkwargs)
                else:
                    raise ValueError(f"Unexpected train_inputs format: {type(first_element)}")
            else:
                raise ValueError("Invalid train_inputs format: empty or not a list")

            # 确保 train_X 是 2D tensor [N, D]
            if train_X.ndim != 2:
                raise ValueError(f"train_X should be 2D, got shape {train_X.shape}")

            # 处理train_targets：确保是2D格式
            train_targets_raw = training_data['train_targets']
            if isinstance(train_targets_raw, list):
                # 多输出模型：[tensor, tensor] -> 堆叠成一个tensor
                train_y = torch.stack(train_targets_raw).T.to(**self.tkwargs)
            else:
                # 单输出模型：确保是2D
                train_y = train_targets_raw.to(**self.tkwargs)
                if train_y.ndim == 1:
                    train_y = train_y.unsqueeze(-1)  # 转换为 [N, 1] 格式

            # 验证维度匹配
            logger.info(f"Using saved training data for model reconstruction: X shape={train_X.shape}, Y shape={train_y.shape}")
            logger.info(f"Target dimension from architecture: {self.target_dimension}, Y columns: {train_y.shape[1] if train_y.ndim > 1 else 1}")

            # 确保 X 和 Y 的样本数量一致
            if train_X.shape[0] != train_y.shape[0]:
                raise ValueError(f"X and Y must have same number of samples (got X: {train_X.shape[0]}, Y: {train_y.shape[0]})")
        else:
            # 回退到虚拟数据（不推荐，但为了兼容性）
            input_dim = architecture.get('input_dim', len(self.feature_names) if self.feature_names else 1)
            train_X = torch.zeros(2, input_dim, **self.tkwargs)
            train_y = torch.zeros(2, 1, **self.tkwargs) if not architecture.get('is_multi_output', False) else torch.zeros(2, architecture['target_dimension'], **self.tkwargs)
            logger.warning("Using dummy data for model reconstruction (predictions may be incorrect)")
        
        if architecture.get('is_multi_output', False):
            # 多输出模型
            if train_y.ndim == 1:
                train_y = train_y.unsqueeze(-1)
            
            # 创建ModelListGP
            models = []
            for i in range(self.target_dimension):
                train_y_single = train_y[:, i:i+1] if train_y.shape[1] > 1 else train_y
                
                if self.outcome_transform:
                    outcome_transform = Standardize(m=1)
                else:
                    outcome_transform = None
                    
                single_model = SingleTaskGP(
                    train_X,
                    train_y_single,
                    outcome_transform=outcome_transform
                ).to(**self.tkwargs)
                models.append(single_model)
            
            self.model = ModelListGP(*models)
            
            # 创建联合边际似然 - 使用正确的构造方式
            self.mll = SumMarginalLogLikelihood(self.model.likelihood, self.model)
            
        else:
            # 单输出模型
            if train_y.ndim == 1:
                train_y = train_y.unsqueeze(-1)
            
            if self.outcome_transform:
                outcome_transform = Standardize(m=1)
            else:
                outcome_transform = None
                
            self.model = SingleTaskGP(
                train_X, 
                train_y,
                outcome_transform=outcome_transform
            ).to(**self.tkwargs)
            
            # 创建边际似然
            self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        
        # 设置为训练模式以便加载参数
        self.model.train()
        
        logger.info(f"Model architecture reconstructed: {architecture['model_class']} with {self.target_dimension} output(s)")

    def _create_model_architecture(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        重新创建模型架构（用于安全加载）
        
        Args:
            X: 训练特征数据
            y: 训练目标数据
        """
        # 确保输入是numpy数组
        X = np.asarray(X)
        y = np.asarray(y)
        
        # 数据预处理
        if self.scaler_X is not None:
            X_scaled = self.scaler_X.transform(X)
        else:
            X_scaled = X
            
        # 转换为PyTorch张量
        X_tensor = torch.tensor(X_scaled, **self.tkwargs)
        y_tensor = torch.tensor(y, **self.tkwargs)
        
        # 确保正确的维度
        if y_tensor.ndim == 1:
            y_tensor = y_tensor.unsqueeze(-1)
        
        # 根据目标维度选择模型类型
        if self.target_dimension == 1:
            # 单输出GP
            if self.outcome_transform:
                outcome_transform = Standardize(m=1)
            else:
                outcome_transform = None
                
            self.model = SingleTaskGP(
                X_tensor, 
                y_tensor,  # 保持2维形状
                outcome_transform=outcome_transform
            ).to(**self.tkwargs)
            
            # 创建边际似然
            self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
            
        else:
            # 多输出GP - 使用ModelListGP
            models = []
            for i in range(self.target_dimension):
                if self.outcome_transform:
                    outcome_transform = Standardize(m=1)
                else:
                    outcome_transform = None
                    
                single_model = SingleTaskGP(
                    X_tensor,
                    y_tensor[:, i:i+1],
                    outcome_transform=outcome_transform
                ).to(**self.tkwargs)
                models.append(single_model)
            
            self.model = ModelListGP(*models)
            
            # 为多输出模型创建联合边际似然
            mlls = [ExactMarginalLogLikelihood(model.likelihood, model) for model in self.model.models]
            self.mll = SumMarginalLogLikelihood(*mlls) if len(mlls) > 1 else mlls[0]
            
        # 设置为训练模式以便加载参数
        self.model.train()
        
        logger.info(f"Model architecture recreated: {type(self.model).__name__} with {self.target_dimension} output(s)")

    def initialize_loaded_model(self, X: np.ndarray, y: np.ndarray) -> 'GPWrapper':
        """
        Initialize a safely loaded model with training data.
        
        Args:
            X: Training features (used to reconstruct architecture)
            y: Training targets (used to reconstruct architecture)
            
        Returns:
            Self for method chaining
        """
        if hasattr(self.model, '_initialize_from_data'):
            self.model._initialize_from_data(X, y)
            # 将实际的模型对象替换为初始化后的模型
            self.model = self.model.wrapper.model
        else:
            logger.warning("Model does not require initialization or is already initialized")
            
        return self
        
    def reconstruct_from_training_data(self, X: np.ndarray, y: np.ndarray) -> 'GPWrapper':
        """
        Reconstruct model architecture from training data (for old state_dict format).
        
        Args:
            X: Training features (used to determine architecture)
            y: Training targets (used to determine architecture)
            
        Returns:
            Self for method chaining
        """
        if not hasattr(self, '_saved_state_dict'):
            raise ValueError("No saved state_dict found. This method is only for old format models.")
            
        logger.info("Reconstructing GP model architecture from training data...")
        
        # Prepare data to match original format
        X_array, _ = self._prepare_features(X)
        y_array, _, _ = self._prepare_targets(y, self.target_dimension)
        
        # Scale features if scaler exists
        if self.scaler_X:
            X_scaled = self.scaler_X.transform(X_array)
        else:
            X_scaled = X_array
            
        # Convert to tensors
        train_X = torch.tensor(X_scaled, **self.tkwargs)
        train_Y = torch.tensor(y_array, **self.tkwargs)
        
        # Rebuild model architecture
        self.model, self.mll = self._build_model(train_X, train_Y)
        
        # Load the saved state_dict
        self.model.load_state_dict(self._saved_state_dict)
        self.model.eval()
        
        # Clean up
        delattr(self, '_saved_state_dict')
        
        logger.info("Successfully reconstructed GP model from training data")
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