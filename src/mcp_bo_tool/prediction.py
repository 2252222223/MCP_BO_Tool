"""
Prediction Engine

This module provides prediction functionality for both 
batch and real-time inference scenarios.

Updated to support Gaussian Process Regression models with uncertainty quantification.
For GP models, uncertainty is obtained directly from the model's posterior distribution.
"""

import logging
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
import uuid
import zipfile
import os
from .config import BASE_URL,DOWNLOAD_URL,get_download_url,get_static_url
from .model_manager import ModelManager
from .data_utils import DataProcessor
from .data_preprocessing import DataPreprocessor
from .academic_report_generator import AcademicReportGenerator

logger = logging.getLogger(__name__)

class PredictionEngine:
    """
    Handles model predictions for various input formats.
    
    Features:
    - Batch prediction from files
    - Real-time prediction from values
    - Confidence/probability estimation
    - Feature contribution analysis
    - Detailed prediction reports
    """
    
    def __init__(self, models_dir: str = "trained_models"):
        """
        Initialize PredictionEngine.
        
        Args:
            models_dir: Directory containing trained models
        """
        self.model_manager = ModelManager(models_dir)
        self.data_processor = DataProcessor()
        self.academic_report_generator = AcademicReportGenerator()
        logger.info("Initialized PredictionEngine")
        
    def predict_from_file(
        self,
        model_id: str,
        data_source: Union[str, pd.DataFrame],
        output_path: Optional[str] = None,
        include_confidence: bool = True,
        generate_report: bool = True,
        save_intermediate_files: bool = True
    ) -> Dict[str, Any]:
        """
        Make batch predictions from a file.
        
        Args:
            model_id: Unique identifier for the trained model
            data_source: Path to prediction data file or DataFrame
            output_path: Path to save prediction results
            include_confidence: Whether to include confidence scores
            generate_report: Whether to generate detailed report
            save_intermediate_files: Whether to save all intermediate files (original, processed, etc.)
            
        Returns:
            Prediction results and analysis
        """
        try:
            start_time = datetime.now()
            prediction_id = str(uuid.uuid4())
            
            logger.info(f"Starting batch prediction with model {model_id}")
            
            # Create prediction folder structure
            prediction_folder = self._create_prediction_folder(prediction_id, model_id, save_intermediate_files)
            
            # Load model
            model = self._load_model(model_id)
            model_info = self.model_manager.get_model_info(model_id)
            
            # Load preprocessing pipeline if available
            preprocessor = self._load_preprocessing_pipeline(model_id)
            
            # Load and prepare data
            if isinstance(data_source, str):
                logger.info(f"Loading data from file: {data_source}")
                df_original = self.data_processor.load_data(data_source)
                original_file_path = data_source
            else:
                logger.info("Using provided DataFrame")
                df_original = data_source.copy()
                original_file_path = None
            
            # Save original data if requested
            if save_intermediate_files and prediction_folder:
                original_data_path = prediction_folder / "01_original_data.csv"
                df_original.to_csv(original_data_path, index=False)
                logger.info(f"Saved original data to: {original_data_path}")
            
            # Apply preprocessing if available
            if preprocessor:
                logger.info("Applying preprocessing pipeline to input data")
                expected_features = preprocessor.feature_names_in
                self._validate_features(df_original, expected_features)
                
                # Use only the original features for preprocessing
                X_raw = df_original[expected_features]
                X_processed = preprocessor.transform_features(X_raw)
                feature_names_used = preprocessor.feature_names_out
                
                # Save processed features if requested
                if save_intermediate_files and prediction_folder:
                    df_processed = pd.DataFrame(X_processed, columns=feature_names_used)
                    processed_data_path = prediction_folder / "02_processed_features.csv"
                    df_processed.to_csv(processed_data_path, index=False)
                    logger.info(f"Saved processed features to: {processed_data_path}")
                
            else:
                # Fallback to original feature handling
                expected_features = model_info['feature_names']
                self._validate_features(df_original, expected_features)
                X_processed = df_original[expected_features].values
                feature_names_used = expected_features
            
            logger.info(f"Making predictions for {len(df_original)} samples")
            
            # Make predictions on processed features
            # For GP models, try to get uncertainty information along with predictions
            predictions_processed = None
            prediction_std = None
            
            if hasattr(model, 'predict') and hasattr(model, 'posterior'):
                # This is likely a GP model - try to get uncertainty
                try:
                    predictions_processed, prediction_std = model.predict(X_processed, return_std=True)
                    logger.info("GP model predictions obtained with uncertainty information")
                except TypeError:
                    # Fallback if return_std parameter is not supported
                    predictions_processed = model.predict(X_processed)
                    logger.info("GP model predictions obtained without uncertainty (fallback)")
            else:
                # Standard model prediction (Random Forest, XGBoost, etc.)
                predictions_processed = model.predict(X_processed)
                logger.info("Standard model predictions obtained")
            
            # Apply inverse target transformation if available
            predictions_original_scale = predictions_processed.copy()
            if preprocessor and preprocessor.target_is_fitted and model_info['task_type'] == 'regression':
                logger.info("Applying inverse target transformation to predictions")
                predictions_original_scale = preprocessor.inverse_transform_target(predictions_processed)
            
            # Get confidence scores if requested
            confidence_scores = None
            confidence_intervals = None
            print("*"*100)
            print("include_confidence",include_confidence)
            print("*"*100)
            if include_confidence:
                # For GP models, use prediction standard deviation if available
                if prediction_std is not None:
                    # Calculate confidence intervals: mean ± 2*std (95% confidence interval)
                    # Apply to processed scale predictions first
                    lower_bound_processed = predictions_processed - 2.0 * prediction_std
                    upper_bound_processed = predictions_processed + 2.0 * prediction_std
                    
                    # Transform confidence intervals to original scale if needed
                    if preprocessor and preprocessor.target_is_fitted and model_info['task_type'] == 'regression':
                        lower_bound_original = preprocessor.inverse_transform_target(lower_bound_processed)
                        upper_bound_original = preprocessor.inverse_transform_target(upper_bound_processed)
                        logger.info("Confidence intervals transformed to original scale")
                    else:
                        lower_bound_original = lower_bound_processed
                        upper_bound_original = upper_bound_processed
                    
                    # Store confidence intervals
                    confidence_intervals = {
                        'lower_bound': lower_bound_original.tolist() if hasattr(lower_bound_original, 'tolist') else lower_bound_original,
                        'upper_bound': upper_bound_original.tolist() if hasattr(upper_bound_original, 'tolist') else upper_bound_original,
                        'std_processed': prediction_std.tolist() if hasattr(prediction_std, 'tolist') else prediction_std
                    }
                    
                    # Calculate confidence width as a measure of uncertainty (for compatibility)
                    confidence_width = upper_bound_original - lower_bound_original
                    # Convert to confidence score: smaller intervals = higher confidence
                    confidence_scores = (1.0 / (1.0 + confidence_width / np.abs(predictions_original_scale + 1e-8))).tolist()
                    
                    # Handle multi-target predictions
                    if isinstance(confidence_scores[0], (list, np.ndarray)):
                        # Take mean confidence across all targets for each sample
                        confidence_scores = [np.mean(score) for score in confidence_scores]
                    
                    logger.info("GP confidence intervals (mean ± 2*std) calculated and transformed to original scale")
                else:
                    # Fallback to standard confidence calculation
                    confidence_scores = self._get_confidence_scores(model, X_processed, model_info['task_type'])
                    if confidence_scores:
                        logger.info("Confidence calculated using standard method")
            

            
            # Get label mapping for classification tasks
            label_mapping = None
            if model_info['task_type'] == 'classification':
                # Try to get label mapping from model metadata first (preferred)
                if 'label_mapping' in model_info and model_info['label_mapping']:
                    label_mapping = model_info['label_mapping']
                    logger.info(f"Retrieved label mapping from metadata: {label_mapping['class_to_label'] if label_mapping else 'None'}")
                # Fallback to preprocessor if not in metadata
                elif preprocessor and hasattr(preprocessor, 'label_mapping') and preprocessor.label_mapping:
                    label_mapping = preprocessor.label_mapping
                    logger.info(f"Retrieved label mapping from preprocessor: {label_mapping['class_to_label'] if label_mapping else 'None'}")
                else:
                    logger.warning("No label mapping found in metadata or preprocessor for classification task")

            # Save detailed prediction data if requested
            saved_files = {}
            if save_intermediate_files and prediction_folder:
                saved_files = self._save_prediction_details(
                    prediction_folder, df_original, X_processed, 
                    predictions_processed, predictions_original_scale, 
                    confidence_scores, feature_names_used, expected_features,
                    model_info,  # Pass model metadata for target names
                    label_mapping  # Pass label mapping for classification tasks
                )
            print("*"*100)
            print("predictions_original_scale",predictions_original_scale)
            print("*"*100)
            # Prepare results
            predict_metadata = {
                'prediction_id': prediction_id,
                'model_id': model_id,
                'task_type': model_info['task_type'],
                'predictions': predictions_processed.tolist(),
                'raw_predictions': predictions_original_scale.tolist(),  # Keep raw numeric predictions for label mapping
                'num_predictions': len(predictions_original_scale),
                'confidence_scores': confidence_scores,
                'confidence_intervals': confidence_intervals,  # Add confidence intervals for GP models
                'label_mapping': label_mapping,  # Add label mapping for classification tasks
                'prediction_folder': str(prediction_folder) if save_intermediate_files else None,
                'saved_files': saved_files if save_intermediate_files else {},
                'model_metadata': model_info,  # Include full model metadata for target names
                'prediction_metadata': {
                    'prediction_timestamp': datetime.now().isoformat(),
                    'data_shape': df_original.shape,
                    'feature_names': expected_features,
                    'processed_feature_names': feature_names_used,
                    'original_file_path': original_file_path,
                    'preprocessing_applied': preprocessor is not None,
                    'prediction_time_seconds': (datetime.now() - start_time).total_seconds(),
                    'tool_input_details': {
                        'model_id': model_id,
                        'data_source': data_source if isinstance(data_source, str) else 'DataFrame',
                        'output_path': output_path,
                        'include_confidence': include_confidence,
                        'generate_report': generate_report,
                        'save_intermediate_files': save_intermediate_files
                    }
                }
            }
            
            # Save prediction metadata if intermediate files were requested
            if save_intermediate_files and prediction_folder:
                try:
                    self._save_prediction_form_values_results_metadata(predict_metadata, prediction_folder)
                except Exception as save_error:
                    logger.error(f"Failed to save prediction metadata: {str(save_error)}")

            # Save results if output path provided
            results = {
                'model_id': model_id,
                'task_type': model_info['task_type'] if model_info else 'unknown',
                'target_name': model_info.get('target_names', ['unknown'])[0] if model_info and model_info.get('target_names') else 'unknown',
                'predictions': predictions_original_scale.tolist()[:10],
                'confidence_scores': confidence_scores[:10],
                'num_predictions': len(predictions_original_scale),
                'input_data': df_original.to_dict(orient='records')[:10],
            }
            if output_path:
                self._save_predictions(results, output_path)
                results['output_path'] = output_path
            
            # Generate detailed report if requested
            if generate_report:
                try:
                    # Generate both HTML and markdown reports
                    html_report_path = self._generate_prediction_report(predict_metadata, df_original, prediction_folder, model_info)
                    # Calculate relative path for HTML report
                    try:
                        html_relative_path = get_static_url(html_report_path)
                        results['predicttion_report_summary_html_path'] = f"result only show the first 10 predictions, You can find the html prediction report summary in {html_relative_path}"
                    except Exception:
                        # Robust fallback: if path is outside DOWNLOAD_URL or empty, just return file path
                        try:
                            relative = Path(html_report_path).relative_to(DOWNLOAD_URL)
                            results['predicttion_report_summary_html_path'] = f"You can find the html prediction report summary in {BASE_URL}/static/{relative.as_posix()}"
                        except Exception:
                            results['predicttion_report_summary_html_path'] = f"HTML report generated at {html_report_path}"
                    
                    # Generate markdown experiment report and create archive (only if prediction_folder exists)
                    if prediction_folder:
                        #markdown_report_path = self.academic_report_generator.generate_prediction_experiment_report_from_folder(prediction_folder)
                        
                        # Create prediction archive
                        prediction_archive_path = self._create_prediction_archive(prediction_folder, prediction_id)
                        if prediction_archive_path:
                            # Use the archive path instead of folder path
                            try:
                                archive_relative_path = get_download_url(prediction_archive_path)
                                results['prediction_details'] = f"""All detailed prediction data are saved in {archive_relative_path},
                            which can be downloaded by users for reproducibility and academic research reference.  """
                            except ValueError:
                                # Fallback if relative path calculation fails
                                results['prediction_details'] = f"""All detailed prediction data are saved in {BASE_URL}/download/file/{Path(prediction_archive_path).name},
                            which can be downloaded by users for reproducibility and academic research reference.  """
                        else:
                            # Fallback to folder path if archive creation fails
                            try:
                                folder_relative_path = get_download_url(prediction_folder)
                                results['prediction_details'] = f"""All detailed prediction data are saved in {folder_relative_path},
                            which can be downloaded by users for reproducibility and academic research reference.  """
                            except ValueError:
                                results['prediction_details'] = f"""All detailed prediction data are saved in {BASE_URL}/download/file/{Path(prediction_folder).name},
                            which can be downloaded by users for reproducibility and academic research reference.  """

                    logger.info(f"Generated HTML report: {html_report_path}")
                except Exception as report_error:
                    logger.error(f"Failed to generate reports: {str(report_error)}")
                    results['report_error'] = str(report_error)
            
            logger.info(f"Batch prediction completed successfully in {predict_metadata['prediction_metadata']['prediction_time_seconds']:.2f} seconds")
            return results
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            raise
        
    def predict_from_values(
        self,
        model_id: str,
        feature_values: Union[List[float], List[List[float]], Dict[str, float], List[Dict[str, float]]],
        feature_names: Optional[List[str]] = None,
        include_confidence: bool = True,
        save_intermediate_files: bool = True,
        generate_report: bool = True,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Make predictions from feature values for real-time inference.
        
        Supports both single and batch predictions:
        - Single: [1, 2, 3] or {'feature1': 1, 'feature2': 2}
        - Batch: [[1, 2, 3], [4, 5, 6]] or [{'feature1': 1}, {'feature1': 4}]
        
        Args:
            model_id: Unique identifier for the trained model
            feature_values: Feature values in various formats (single or batch)
            feature_names: Names of features (required if feature_values is a list of lists)
            include_confidence: Whether to include confidence scores
            save_intermediate_files: Whether to save CSV files and detailed prediction data
            generate_report: Whether to generate prediction experiment report
            output_path: Custom output path for prediction files (optional)
            
        Returns:
            Prediction results and analysis
        """
        start_time = datetime.now()
        prediction_id = str(uuid.uuid4())
        

        logger.info(f"Starting real-time prediction with model {model_id}")
        
        # Initialize variables to avoid scope issues
        prediction_folder = None
        model_info = None
        expected_features = None
        feature_names_used = None
        df_original = None
        X = None
        confidence_scores = None
        confidence_intervals = None
        formatted_predictions = None
        formatted_raw_predictions = None
        display_predictions = None
        prediction_processed = None
        prediction_original = None
        prediction_std = None
        label_mapping = None
        is_batch = False
        
        try:
            error_occurred = False
            error_message = ""
            
            # Load model and get info
            model = self._load_model(model_id)
            model_info = self.model_manager.get_model_info(model_id)
            logger.info(f"Successfully loaded model: {model_id}")

            # Get expected features from model metadata
            if 'feature_names' in model_info:
                expected_features = model_info['feature_names']
            elif 'training_features' in model_info:
                expected_features = model_info['training_features']
            else:
                raise ValueError("Model metadata does not contain feature information")
            
            # Load preprocessing pipeline if available
            preprocessor = self._load_preprocessing_pipeline(model_id)

            # Determine if this is batch prediction and prepare data
            is_batch = self._is_batch_input(feature_values)
            
            # Create prediction folder early for error handling
            if save_intermediate_files:
                prediction_folder = self._create_prediction_folder(prediction_id, model_id, save_intermediate_files)
            
            # Prepare original data DataFrame
            if preprocessor:
                df_original = self._prepare_dataframe_for_preprocessing(feature_values, feature_names, expected_features, is_batch)
            else:
                # Create DataFrame from direct feature values
                if is_batch:
                    if isinstance(feature_values[0], dict):
                        df_original = pd.DataFrame(feature_values)
                    else:
                        df_original = pd.DataFrame(feature_values, columns=expected_features)
                else:
                    if isinstance(feature_values, dict):
                        df_original = pd.DataFrame([feature_values])
                    else:
                        df_original = pd.DataFrame([feature_values], columns=expected_features)
            
            # Save original data early
            if prediction_folder:
                original_data_path = prediction_folder / "01_original_data.csv"
                df_original.to_csv(original_data_path, index=False)
                logger.info(f"Saved original data to: {original_data_path}")
            
            if preprocessor:
                # Use preprocessing pipeline
                # Validate features
                self._validate_features(df_original, expected_features)
                
                # Apply preprocessing with proper type enforcement
                logger.info("Applying preprocessing pipeline to input values")
                df_typed = self._enforce_training_data_types(df_original[expected_features], preprocessor)
                X = preprocessor.transform_features(df_typed)
                feature_names_used = preprocessor.feature_names_out
            else:
                # No preprocessing - use features directly
                X = self._prepare_feature_array_batch(feature_values, feature_names, expected_features, is_batch)
                feature_names_used = expected_features
            
            # Save processed features
            if prediction_folder:
                df_processed = pd.DataFrame(X, columns=feature_names_used)
                processed_data_path = prediction_folder / "02_processed_features.csv"
                df_processed.to_csv(processed_data_path, index=False)
                logger.info(f"Saved processed features to: {processed_data_path}")
            
            # Make prediction
            if is_batch:
                logger.info(f"Making batch prediction for {X.shape[0]} samples")
            else:
                logger.info("Making single prediction")
                
            # For GP models, try to get uncertainty information along with predictions
            prediction_processed = None
            prediction_std = None
            
            if hasattr(model, 'predict') and hasattr(model, 'posterior'):
                # This is likely a GP model - try to get uncertainty
                try:
                    prediction_processed, prediction_std = model.predict(X, return_std=True)
                    logger.info("GP model prediction obtained with uncertainty information")
                except (ValueError, TypeError) as e:
                    error_msg = str(e)
                    
                    if "requires initialization" in error_msg or "old safe format" in error_msg:
                        # GP model needs initialization with training data
                        try:
                            # Try to initialize the model if it has saved training data
                            if hasattr(model, 'saved_data') and hasattr(model, '_initialize_from_data'):
                                # SafeLoadedGPModel case
                                training_data = model.saved_data.get('training_data', {})
                                if training_data and 'train_inputs' in training_data and 'train_targets' in training_data:
                                    # Extract training data and initialize
                                    train_X = training_data['train_inputs'][0].numpy()
                                    train_y = training_data['train_targets'].numpy()
                                    
                                    model._initialize_from_data(train_X, train_y)
                                    
                                    # Now try prediction again
                                    prediction_processed, prediction_std = model.predict(X, return_std=True)
                                    logger.info("GP model prediction obtained with uncertainty after auto-initialization")
                                else:
                                    raise ValueError("No training data found in saved GP model")
                            else:
                                raise ValueError("Cannot auto-initialize: model doesn't support initialization")
                        except Exception as init_error:
                            logger.error(f"Auto-initialization failed: {init_error}")
                            raise ValueError(
                                "GP model requires initialization with training data but auto-initialization failed. "
                                f"Error: {init_error}. Please retrain the model or provide training data manually."
                            )
                    elif "state_dict format" in error_msg:
                        # Model loaded from old state_dict format
                        logger.error("GP model was loaded from an old state_dict format. "
                                   "Please retrain the model to generate a complete saved state.")
                        raise ValueError(
                            "GP model was loaded from an old format that is incomplete. "
                            "Please retrain the model to generate a proper saved state."
                        )
                    else:
                        # Other error - try fallback without std
                        try:
                            prediction_processed = model.predict(X)
                            logger.info("GP model prediction obtained without uncertainty (fallback after error)")
                        except Exception as fallback_error:
                            logger.error(f"GP model prediction failed completely: {fallback_error}")
                            raise ValueError(f"GP model prediction failed: {fallback_error}")
            else:
                # Standard model prediction (Random Forest, XGBoost, etc.)
                prediction_processed = model.predict(X)  # This is in processed/normalized scale
                logger.info("Standard model prediction obtained")
            
            # Save numeric predictions before any label transformation
            prediction_numeric = prediction_processed.copy()
            
            # Apply inverse target transformation if available
            if preprocessor and hasattr(preprocessor, 'inverse_transform_target'):
                logger.info("Applying inverse target transformation to prediction")
                prediction_original = preprocessor.inverse_transform_target(prediction_processed)
                print("*"*100)
                print("prediction_original",prediction_original)
            else:
                prediction_original = prediction_processed  # No transformation needed
          
  
            # Use original scale prediction for final results (backward compatibility)
            prediction = prediction_original
            
            # Get confidence intervals (GP models only)
            confidence_intervals = None
            if include_confidence:
                # For GP models, use prediction standard deviation if available
                if prediction_std is not None:
                    logger.info("Calculating GP confidence intervals (mean ± 2*std)")
                    
                    # Calculate confidence intervals: mean ± 2*std (95% confidence interval)
                    # Apply to processed scale predictions first
                    lower_bound_processed = prediction_processed - 2.0 * prediction_std
                    upper_bound_processed = prediction_processed + 2.0 * prediction_std
                    
                    # Transform confidence intervals to original scale if needed
                    if preprocessor and hasattr(preprocessor, 'inverse_transform_target'):
                        lower_bound_original = preprocessor.inverse_transform_target(lower_bound_processed)
                        upper_bound_original = preprocessor.inverse_transform_target(upper_bound_processed)
                        logger.info("Confidence intervals transformed to original scale")
                    else:
                        lower_bound_original = lower_bound_processed
                        upper_bound_original = upper_bound_processed
                    
                    # Store confidence intervals
                    confidence_intervals = {
                        'lower_bound': lower_bound_original.tolist() if hasattr(lower_bound_original, 'tolist') else lower_bound_original,
                        'upper_bound': upper_bound_original.tolist() if hasattr(upper_bound_original, 'tolist') else upper_bound_original,
                        'std_processed': prediction_std.tolist() if hasattr(prediction_std, 'tolist') else prediction_std
                    }
                    
                    logger.info("GP confidence intervals (mean ± 2*std) calculated and transformed to original scale")

            # Format predictions for regression task only
            formatted_predictions = self._format_predictions(prediction_original, 'regression', is_batch)
            display_predictions = formatted_predictions
            

            
        except Exception as e:
            error_occurred = True
            error_message = str(e)
            logger.error(f"Error during prediction: {error_message}")
            
            # Set default values for failed predictions
            if model_info is None:
                model_info = {'task_type': 'unknown', 'model_id': model_id}
            if formatted_predictions is None:
                formatted_predictions = []
            if display_predictions is None:
                display_predictions = []
            if formatted_raw_predictions is None:
                formatted_raw_predictions = []
        
        # Create prediction folder and save detailed files if requested
        saved_files = {}
  


        if save_intermediate_files and prediction_folder:
            try:
                # Get detailed model metadata for proper target names
                model_metadata = model_info if model_info else {'task_type': 'unknown'}
                
                # Save detailed prediction files including CSVs
                saved_files = self._save_prediction_details(
                    prediction_folder=prediction_folder,
                    df_original=df_original,
                    X_processed=X,
                    predictions_processed=prediction_processed if (preprocessor and hasattr(preprocessor, 'inverse_transform_target')) else None,
                    predictions_original=formatted_predictions,  # Use numeric predictions for CSV saving
                    confidence_intervals=confidence_intervals,
                    processed_feature_names=feature_names_used if feature_names_used else [],
                    original_feature_names=expected_features if expected_features else [],
                    model_metadata=model_metadata,
                    error_occurred=error_occurred,
                    error_message=error_message,
                )
                
                logger.info(f"Saved prediction files: {list(saved_files.keys())}")

                # Save prediction results to file

            except Exception as save_error:
                logger.error(f"Failed to save prediction details: {str(save_error)}")
        
        print(">>>>>> display_predictions",display_predictions)
        print(">>>>>> prediction_original",prediction_original)
        # Prepare metadata for reports (always needed)
        predict_metadata = {
            'model_id': model_id,
            'task_type': model_info['task_type'] if model_info else 'unknown',
            'is_batch': is_batch,
            'predictions': display_predictions,  # Use display predictions (with labels for classification)
            'raw_predictions': formatted_predictions,  # Keep raw numeric predictions for label mapping in reports
            'confidence_scores': confidence_scores,
            'confidence_intervals': confidence_intervals,  # Add confidence intervals for GP models
            'label_mapping': label_mapping if label_mapping else None,  # Add label mapping for classification tasks
            'error_occurred': error_occurred,
            'error_message': error_message if error_occurred else None,
            'prediction_id': prediction_id,  # Add prediction_id field
            'prediction_metadata': {
                'prediction_timestamp': datetime.now().isoformat(),
                'feature_names': expected_features if expected_features else [],
                'feature_values': X.tolist() if X is not None else [],
                'num_samples': X.shape[0] if X is not None else 0,
                'prediction_time_seconds': (datetime.now() - start_time).total_seconds(),
                'tool_input_details': {
                    'model_id': model_id,
                    'feature_values': feature_values,
                    'feature_names': feature_names,
                    'include_confidence': include_confidence,
                    'save_intermediate_files': save_intermediate_files,
                    'generate_report': generate_report,
                    'output_path': output_path
                }
            },
            'saved_files': saved_files if save_intermediate_files else {}
        }

        # Save prediction metadata if intermediate files were requested
        if save_intermediate_files and prediction_folder:
            try:
                self._save_prediction_form_values_results_metadata(predict_metadata, prediction_folder)
            except Exception as save_error:
                logger.error(f"Failed to save prediction metadata: {str(save_error)}")

        #精简返回结果
        results = {
            'model_id': model_id,
            'task_type': model_info['task_type'] if model_info else 'unknown',
            'is_batch': is_batch,
            'target_name': model_info.get('target_names', ['unknown'])[0] if model_info and model_info.get('target_names') else 'unknown',
            #'predictions': display_predictions,  # Use display predictions (with labels for classification)
            'predictions': display_predictions,  # Keep raw numeric predictions for label mapping in reports
            'confidence_intervals': confidence_intervals,
            'prediction_metadata': {
                'prediction_timestamp': datetime.now().isoformat(),
                'feature_names': expected_features if expected_features else [],
                'feature_values': X.tolist() if X is not None else [],
                'num_samples': X.shape[0] if X is not None else 0,
                'prediction_time_seconds': (datetime.now() - start_time).total_seconds(),
            }
        }


        #Generate report if requested (always try to generate, even on errors)
        if generate_report:
            try:
                # Create input DataFrame for report generation
                input_df = df_original if df_original is not None else pd.DataFrame()
                
                # Generate both HTML and markdown reports
                html_report_path = self._generate_prediction_report(predict_metadata, input_df, prediction_folder,model_info)
                # Calculate relative path for HTML report
                try:
                    html_relative_path = get_static_url(html_report_path)

                    results['predicttion_report_summary_html_path'] = f"You can find the html prediction report summary in {html_relative_path}"
                except Exception:
                    # Robust fallback: if path is outside DOWNLOAD_URL or empty, just return file path
                    try:
                        relative = Path(html_report_path).relative_to(DOWNLOAD_URL)
                        results['predicttion_report_summary_html_path'] = f"You can find the html prediction report summary in {BASE_URL}/static/{relative.as_posix()}"
                    except Exception:
                        results['predicttion_report_summary_html_path'] = f"HTML report generated at {html_report_path}"
                
                # Generate markdown experiment report (only if prediction_folder exists)
                if prediction_folder:
                    markdown_report_path = self.academic_report_generator.generate_prediction_experiment_report_from_folder(prediction_folder)
                    # results['experiment_report'] = markdown_report_path
                    # results['markdown_report'] = markdown_report_path

                    # Create prediction archive
                    prediction_archive_path = self._create_prediction_archive(prediction_folder, prediction_id)
                    if prediction_archive_path:
                        # Use the archive path instead of folder path
                        archive_relative_path = get_download_url(prediction_archive_path)
                        results['prediction_details'] = f"""All detailed prediction data are saved in {archive_relative_path},
                        which can be downloaded by users for reproducibility and academic research reference.  """

                    else:
                        # Fallback to folder path if archive creation fails
                        try:
                            folder_relative_path = get_download_url(prediction_folder)
                            results['prediction_details'] = f"""All detailed prediction data are saved in {folder_relative_path},
                        which can be downloaded by users for reproducibility and academic research reference.  """
                        except ValueError:
                            results['prediction_details'] = f"""All detailed prediction data are saved in {BASE_URL}/download/file/{Path(prediction_folder).name},
                        which can be downloaded by users for reproducibility and academic research reference.  """

                    logger.info(f"Generated Markdown experiment report: {markdown_report_path}")
                
                logger.info(f"Generated HTML report: {html_report_path}")
            except Exception as report_error:
                logger.error(f"Failed to generate reports: {str(report_error)}")
                results['report_error'] = str(report_error)
        
        # Maintain backward compatibility for single predictions
        # if not is_batch and display_predictions is not None:
        #     results['prediction'] = display_predictions[0] if isinstance(display_predictions, list) else display_predictions
        #     results['confidence_score'] = confidence_scores[0] if confidence_scores else None
        
        if error_occurred:
            logger.error(f"Real-time prediction completed with errors in {results['prediction_metadata']['prediction_time_seconds']:.4f} seconds: {error_message}")
        else:
            logger.info(f"Real-time prediction completed successfully in {results['prediction_metadata']['prediction_time_seconds']:.4f} seconds")
                #精简返回结果


        return results
    
    def _load_model(self, model_id: str) -> Any:
        """Load model from model manager."""
        try:
            model = self.model_manager.load_model(model_id)
            logger.info(f"Successfully loaded model: {model_id}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model {model_id}: {str(e)}")
            raise ValueError(f"Model {model_id} not found or failed to load")
    
    def _load_preprocessing_pipeline(self, model_id: str) -> Optional[DataPreprocessor]:
        """Load preprocessing pipeline if available."""
        try:
            # Get model directory
            model_info = self.model_manager.get_model_info(model_id)
            model_dir = Path(self.model_manager.models_dir) / model_id
            
            # Check for preprocessing pipeline file
            pipeline_path = model_dir / "preprocessing_pipeline.pkl"
            
            if pipeline_path.exists():
                logger.info(f"Loading preprocessing pipeline from: {pipeline_path}")
                preprocessor = DataPreprocessor()
                preprocessor.load_pipeline(str(pipeline_path))
                return preprocessor
            else:
                logger.info("No preprocessing pipeline found, using original features")
                return None
                
        except Exception as e:
            logger.warning(f"Failed to load preprocessing pipeline: {e}")
            return None
    
    def _validate_features(self, df: pd.DataFrame, expected_features: List[str]):
        """Validate that DataFrame contains expected features."""
        missing_features = set(expected_features) - set(df.columns)
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        extra_features = set(df.columns) - set(expected_features)
        if extra_features:
            logger.warning(f"Extra features found (will be ignored): {extra_features}")
    
    def _prepare_feature_array(
        self, 
        feature_values: Union[List[float], Dict[str, float]], 
        feature_names: Optional[List[str]], 
        expected_features: List[str]
    ) -> np.ndarray:
        """Prepare feature array from various input formats."""
        if isinstance(feature_values, dict):
            # Dictionary format: {feature_name: value}
            missing_features = set(expected_features) - set(feature_values.keys())
            if missing_features:
                raise ValueError(f"Missing required features: {missing_features}")
            
            X = np.array([feature_values[feature] for feature in expected_features])
            
        elif isinstance(feature_values, list):
            # List format: [value1, value2, ...]
            if len(feature_values) != len(expected_features):
                raise ValueError(f"Expected {len(expected_features)} features, got {len(feature_values)}")
            
            X = np.array(feature_values)
            
        else:
            raise ValueError("feature_values must be a list or dictionary")
        
        return X
    
    def _get_confidence_scores(self, model: Any, X: np.ndarray, task_type: str) -> Optional[List[float]]:
        """
        Get confidence scores for predictions.
        
        For classification: Uses maximum class probability as confidence.
        For regression: 
            - GP models: Uses prediction standard deviation (uncertainty) from the model.
              GP models provide principled uncertainty quantification through Bayesian inference.
            - Random Forest: Uses prediction variance from individual trees 
        
        Returns:
            List of confidence scores (0-1), where higher values indicate more confident predictions.
        """
        try:
            if task_type == 'classification':
                # For classification, use maximum probability as confidence
                probabilities = model.predict_proba(X)
                confidence_scores = np.max(probabilities, axis=1).tolist()
                logger.info("Confidence calculated using maximum class probability")
            else:
                # For regression, check if this is a GP model
                if hasattr(model, 'predict') and hasattr(model, 'posterior'):
                    # This is likely a GP model - use prediction uncertainty
                    try:
                        predictions, std = model.predict(X, return_std=True)
                        
                        # Convert standard deviation to confidence (inverse relationship)
                        # Higher std = lower confidence, lower std = higher confidence
                        # Use sigmoid-like transformation to map std to [0,1] range
                        confidence_scores = 1.0 / (1.0 + std)
                        
                        # Handle multi-target predictions
                        if confidence_scores.ndim > 1:
                            # Take mean confidence across all targets for each sample
                            confidence_scores = np.mean(confidence_scores, axis=1)
                        
                        confidence_scores = confidence_scores.tolist()
                        logger.info("Confidence calculated using GP prediction uncertainty (standard deviation)")
                        
                    except TypeError:
                        # Fallback if return_std parameter is not supported
                        logger.warning("GP model does not support return_std parameter, using fallback method")
                        predictions = model.predict(X)
                        # Use inverse of prediction magnitude as a simple confidence measure
                        if predictions.ndim == 1:
                            confidence_scores = [1.0 / (1.0 + abs(pred)) for pred in predictions]
                        else:
                            # Multi-target: average across targets
                            confidence_scores = [1.0 / (1.0 + np.mean(np.abs(pred))) for pred in predictions]
                        logger.info("Confidence calculated using prediction magnitude (GP fallback method)")
                
                elif hasattr(model, 'estimators_'):
                    # Random Forest: Use variance across individual tree predictions
                    individual_predictions = np.array([tree.predict(X) for tree in model.estimators_])
                    
                    # Handle multi-target predictions
                    if individual_predictions.ndim == 3:  # (n_trees, n_samples, n_targets)
                        # Calculate variance for each target separately
                        variances = np.var(individual_predictions, axis=0)  # (n_samples, n_targets)
                        # Convert variance to confidence (inverse relationship)
                        confidence_scores = 1.0 / (1.0 + variances)
                        # Take mean confidence across all targets for each sample
                        confidence_scores = np.mean(confidence_scores, axis=1).tolist()
                    else:  # (n_trees, n_samples) - single target
                        variances = np.var(individual_predictions, axis=0)
                        # Convert variance to confidence (inverse relationship)
                        confidence_scores = (1.0 / (1.0 + variances)).tolist()
                    
                    logger.info("Confidence calculated using Random Forest tree variance")
                else:
                    # Fallback for other models
                    predictions = model.predict(X)
                    # Use inverse of prediction magnitude as a simple confidence measure
                    if predictions.ndim == 1:
                        confidence_scores = [1.0 / (1.0 + abs(pred)) for pred in predictions]
                    else:
                        # Multi-target: average across targets
                        confidence_scores = [1.0 / (1.0 + np.mean(np.abs(pred))) for pred in predictions]
                    
                    logger.info("Confidence calculated using prediction magnitude (fallback method)")
            
            return confidence_scores
            
        except Exception as e:
            logger.warning(f"Failed to compute confidence scores: {str(e)}")
            return None
    
    
    def _create_prediction_folder(self, prediction_id: str, model_id: str, save_intermediate_files: bool) -> Optional[Path]:
        """Create folder structure for prediction results under the model's directory."""
        if not save_intermediate_files:
            return None
            
        try:
            # Create prediction folder under the model's directory
            model_folder = self.model_manager.models_dir / model_id
            if not model_folder.exists():
                logger.error(f"Model folder not found: {model_folder}")
                return None
            
            # Create predictions subdirectory in the model folder
            predictions_base = model_folder / "predictions"
            predictions_base.mkdir(exist_ok=True)
            
            # Create specific prediction folder with unique ID
            prediction_folder = predictions_base / prediction_id
            prediction_folder.mkdir(parents=True, exist_ok=True)
            

            return prediction_folder
            
        except Exception as e:
            logger.error(f"Failed to create prediction folder: {str(e)}")
            return None
    
    def _create_prediction_archive(self, prediction_folder: Path, prediction_id: str) -> Optional[str]:
        """
        Create a ZIP archive of the prediction results folder.
        
        Args:
            prediction_folder: Path to the prediction folder to archive
            prediction_id: Prediction identifier for naming the archive
            
        Returns:
            Path to the created ZIP file, or None if failed
        """
        try:
            # Create archives directory in trained_models if it doesn't exist
            archives_dir = self.model_manager.models_dir / "archives"
            archives_dir.mkdir(exist_ok=True)
            
            # Create ZIP file path with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"prediction_{prediction_id}_{timestamp}.zip"
            zip_path = archives_dir / zip_filename
            
            # Create ZIP archive
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Walk through all files in the prediction folder
                for root, dirs, files in os.walk(prediction_folder):
                    for file in files:
                        file_path = Path(root) / file
                        # Calculate relative path from prediction folder
                        arcname = file_path.relative_to(prediction_folder)
                        zipf.write(file_path, arcname)
                        
            # Calculate file size
            file_size = zip_path.stat().st_size
            file_size_mb = file_size / (1024 * 1024)
            
            logger.info(f"Prediction archive created: {zip_path} ({file_size_mb:.2f} MB)")
            
            # Update prediction metadata with archive information if metadata file exists
            try:
                metadata_path = prediction_folder / "prediction_metadata.json"
                if metadata_path.exists():
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                    
                    # Calculate relative path from project root
                    relative_path = zip_path.relative_to(self.model_manager.models_dir.parent)
                    
                    metadata['archive_info'] = {
                        'archive_path': str(zip_path),
                        'archive_filename': zip_filename,
                        'archive_size_bytes': file_size,
                        'archive_size_mb': round(file_size_mb, 2),
                        'created_at': datetime.now().isoformat(),
                        'download_url': f"/download/file/{relative_path.as_posix()}",
                        'relative_path': str(relative_path.as_posix())
                    }
                    
                    with open(metadata_path, 'w', encoding='utf-8') as f:
                        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
                        
                    logger.info(f"Archive information added to prediction metadata")
                    
            except Exception as e:
                logger.warning(f"Could not update prediction metadata with archive info: {e}")
            
            return str(zip_path)
            
        except Exception as e:
            logger.error(f"Failed to create prediction archive: {e}")
            return None
    
    def _save_prediction_details(
        self, 
        prediction_folder: Path, 
        df_original: pd.DataFrame,
        X_processed: np.ndarray,
        predictions_processed: np.ndarray,
        predictions_original: np.ndarray,
        confidence_intervals: Optional[Dict] = None,
        processed_feature_names: List[str] = None,
        original_feature_names: List[str] = None,
        model_metadata: Optional[Dict] = None,
        error_occurred: bool = False,
        error_message: str = ""
    ) -> Dict[str, str]:
        """Save detailed prediction data to separate files."""
        saved_files = {}
        try:
            # Save original data (01_original_data.csv) if not already saved
            if df_original is not None:
                original_data_path = prediction_folder / "01_original_data.csv"
                if not original_data_path.exists():
                    df_original.to_csv(original_data_path, index=False)
                    logger.info(f"Saved original data to: {original_data_path}")
                saved_files['original_data'] = str(original_data_path)
            
            # Save processed features (02_processed_features.csv) if not already saved
            if X_processed is not None and len(processed_feature_names) > 0:
                processed_data_path = prediction_folder / "02_processed_features.csv"
                if not processed_data_path.exists():
                    df_processed = pd.DataFrame(X_processed, columns=processed_feature_names)
                    df_processed.to_csv(processed_data_path, index=False)
                    logger.info(f"Saved processed features to: {processed_data_path}")
                saved_files['processed_features'] = str(processed_data_path)
            
            # Save error information if there was an error
            if error_occurred:
                error_info_path = prediction_folder / "error_info.txt"
                with open(error_info_path, 'w', encoding='utf-8') as f:
                    f.write(f"Error occurred during prediction:\n")
                    f.write(f"Error message: {error_message}\n")
                    f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                saved_files['error_info'] = str(error_info_path)
                logger.info(f"Saved error information to: {error_info_path}")
                
                # Return early if error occurred and we can't save predictions
                if predictions_original is None:
                    return saved_files
            # Get target names from model metadata
            target_names = []
            if model_metadata:
                target_names = model_metadata.get('target_name', [])
                if not target_names:
                    target_names = model_metadata.get('target_column', [])
            
            # Handle both single-target and multi-target predictions
            # Use predictions_original if predictions_processed is None
            pred_to_check = predictions_processed if predictions_processed is not None else predictions_original
            
            # Determine if this is a classification task
            if not isinstance(predictions_original, np.ndarray):
                predictions_original = np.array(predictions_original)


            if pred_to_check.ndim == 1 or (pred_to_check.ndim == 2 and pred_to_check.shape[1] == 1):
                # Single target
                if predictions_processed is not None:
                    pred_processed_values = predictions_processed.reshape(-1, 1) if predictions_processed.ndim == 1 else predictions_processed
                else:
                    pred_processed_values = predictions_original.reshape(-1, 1) if predictions_original.ndim == 1 else predictions_original
                pred_original_values = predictions_original.reshape(-1, 1) if predictions_original.ndim == 1 else predictions_original
                
                # GP models are regression only - use numeric values directly
                df_pred_processed = pd.DataFrame(pred_processed_values, columns=['prediction_processed_scale'])
                df_pred_original = pd.DataFrame(pred_original_values, columns=['prediction_original_scale'])
            else:
                # Multi-target
                n_targets = pred_to_check.shape[1]
                if target_names and len(target_names) == n_targets:
                    # Use real target names
                    processed_cols = [f'prediction_processed_scale_{name}' for name in target_names]
                    original_cols = [f'prediction_original_scale_{name}' for name in target_names]
                else:
                    # Fallback to generic names
                    processed_cols = [f'prediction_processed_scale_target_{i+1}' for i in range(n_targets)]
                    original_cols = [f'prediction_original_scale_target_{i+1}' for i in range(n_targets)]
                
                if predictions_processed is not None:
                    pred_processed_values = predictions_processed
                else:
                    pred_processed_values = predictions_original
                pred_original_values = predictions_original
                
                df_pred_processed = pd.DataFrame(pred_processed_values, columns=processed_cols)
                df_pred_original = pd.DataFrame(pred_original_values, columns=original_cols)
            print(">>>>>> df_pred_processed",df_pred_processed)
            # Save predictions in processed scale
            pred_processed_path = prediction_folder / "03_predictions_processed_scale.csv"
            df_pred_processed.to_csv(pred_processed_path, index=False)
            saved_files['predictions_processed'] = str(pred_processed_path)
            
            # Save predictions in original scale
            pred_original_path = prediction_folder / "04_predictions_original_scale.csv"
            df_pred_original.to_csv(pred_original_path, index=False)
            saved_files['predictions_original'] = str(pred_original_path)
            
            # Save confidence intervals if available (GP models)
            if confidence_intervals and confidence_intervals.get('lower_bound') is not None:
                lower_bounds = np.array(confidence_intervals['lower_bound'])
                upper_bounds = np.array(confidence_intervals['upper_bound'])
                
                # Handle both single-target and multi-target cases
                if lower_bounds.ndim == 1 or (lower_bounds.ndim == 2 and lower_bounds.shape[1] == 1):
                    # Single target
                    df_intervals = pd.DataFrame({
                        'lower_bound': lower_bounds.flatten() if lower_bounds.ndim == 2 else lower_bounds,
                        'upper_bound': upper_bounds.flatten() if upper_bounds.ndim == 2 else upper_bounds
                    })
                else:
                    # Multi-target
                    n_targets = lower_bounds.shape[1]
                    interval_cols = {}
                    if target_names and len(target_names) == n_targets:
                        # Use real target names
                        for i, name in enumerate(target_names):
                            interval_cols[f'lower_bound_{name}'] = lower_bounds[:, i]
                            interval_cols[f'upper_bound_{name}'] = upper_bounds[:, i]
                    else:
                        # Fallback to generic names
                        for i in range(n_targets):
                            interval_cols[f'lower_bound_target_{i+1}'] = lower_bounds[:, i]
                            interval_cols[f'upper_bound_target_{i+1}'] = upper_bounds[:, i]
                    df_intervals = pd.DataFrame(interval_cols)
                
                intervals_path = prediction_folder / "05_confidence_intervals.csv"
                df_intervals.to_csv(intervals_path, index=False)
                saved_files['confidence_intervals'] = str(intervals_path)
            
            # Create combined results file
            combined_df = df_original[original_feature_names].copy()
            print("*"*100)
            print("combined_df")
            print(combined_df)
            print("*"*100)
            print(pred_to_check,pred_to_check.ndim)
            print("*"*100)
            # Add processed features if different from original
            if len(processed_feature_names) != len(original_feature_names) or processed_feature_names != original_feature_names:
                df_processed_features = pd.DataFrame(X_processed, columns=processed_feature_names)
                for col in processed_feature_names:
                    combined_df[f"{col}_processed"] = df_processed_features[col]
            
            # Add predictions to combined dataframe
            if pred_to_check.ndim == 1 or (pred_to_check.ndim == 2 and pred_to_check.shape[1] == 1):
                # Single target
                if predictions_processed is not None:
                    combined_df['prediction_processed_scale'] = predictions_processed.flatten() if predictions_processed.ndim == 2 else predictions_processed
                else:
                    combined_df['prediction_processed_scale'] = predictions_original.flatten() if predictions_original.ndim == 2 else predictions_original
                combined_df['prediction_original_scale'] = predictions_original.flatten() if predictions_original.ndim == 2 else predictions_original
            else:
                # Multi-target - add each target as a separate column
                n_targets = pred_to_check.shape[1]
                if target_names and len(target_names) == n_targets:
                    # Use real target names
                    for i, name in enumerate(target_names):

                            if predictions_processed is not None:
                                combined_df[f'prediction_processed_scale_{name}'] = predictions_processed[:, i]
                            else:
                                combined_df[f'prediction_processed_scale_{name}'] = predictions_original[:, i]
                            combined_df[f'prediction_original_scale_{name}'] = predictions_original[:, i]
                else:
                    # Fallback to generic names
                    for i in range(n_targets):

                        if predictions_processed is not None:
                            combined_df[f'prediction_processed_scale_target_{i+1}'] = predictions_processed[:, i]
                        else:
                            combined_df[f'prediction_processed_scale_target_{i+1}'] = predictions_original[:, i]
                        combined_df[f'prediction_original_scale_target_{i+1}'] = predictions_original[:, i]
            
            # Add confidence intervals (GP models)
            if confidence_intervals and confidence_intervals.get('lower_bound') is not None:
                lower_bounds = np.array(confidence_intervals['lower_bound'])
                upper_bounds = np.array(confidence_intervals['upper_bound'])
                
                if lower_bounds.ndim == 1 or (lower_bounds.ndim == 2 and lower_bounds.shape[1] == 1):
                    # Single target
                    combined_df['lower_bound'] = lower_bounds.flatten() if lower_bounds.ndim == 2 else lower_bounds
                    combined_df['upper_bound'] = upper_bounds.flatten() if upper_bounds.ndim == 2 else upper_bounds
                else:
                    # Multi-target
                    n_targets = lower_bounds.shape[1]
                    if target_names and len(target_names) == n_targets:
                        # Use real target names
                        for i, name in enumerate(target_names):
                            combined_df[f'lower_bound_{name}'] = lower_bounds[:, i]
                            combined_df[f'upper_bound_{name}'] = upper_bounds[:, i]
                    else:
                        # Fallback to generic names
                        for i in range(n_targets):
                            combined_df[f'lower_bound_target_{i+1}'] = lower_bounds[:, i]
                            combined_df[f'upper_bound_target_{i+1}'] = upper_bounds[:, i]
            
            combined_path = prediction_folder / "06_combined_results.csv"
            combined_df.to_csv(combined_path, index=False)
            saved_files['combined_results'] = str(combined_path)
            
            logger.info(f"Saved detailed prediction files to: {prediction_folder}")
            return saved_files
            
        except Exception as e:
            logger.error(f"Failed to save prediction details: {str(e)}")
            return {}

    def _save_prediction_form_values_results_metadata(self, metadata: Dict[str, Any], prediction_folder: Path):
            # Prepare metadata
        try:
            print(">>> save_prediction_form_values_results_metadata")
            print(">>>>>> metadata",metadata)
            metadata['folder_structure'] = {
                '01_original_data.csv': 'Original input data as provided',
                '02_processed_features.csv': 'Features after preprocessing/normalization',
                '03_predictions_processed_scale.csv': 'Predictions in processed/normalized scale',
                '04_predictions_original_scale.csv': 'Predictions transformed back to original scale',
                '05_confidence_scores.csv': 'Confidence/uncertainty scores for each prediction',
                '06_combined_results.csv': 'All data combined: features + predictions + confidence',
                'prediction_summary.json': 'Complete prediction results and metadata',
                'prediction_report.html': 'Detailed HTML report'
            }

            metadata_path = prediction_folder / "prediction_metadata.json"
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            logger.info(f"Prediction metadata saved to: {metadata_path}")
        except Exception as e:
            logger.error(f"Failed to save prediction metadata: {str(e)}")


    def _save_predictions(self, results: Dict[str, Any], output_path: str):
        """Save prediction results to file."""
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save as JSON
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            # Also save to prediction folder if available
            if results.get('prediction_folder'):
                prediction_folder = Path(results['prediction_folder'])
                summary_path = prediction_folder / "prediction_summary.json"
                with open(summary_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                logger.info(f"Prediction summary saved to: {summary_path}")
            
            logger.info(f"Prediction results saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save predictions: {str(e)}")
            raise
    
    def _generate_prediction_report(self, results: Dict[str, Any], input_data: pd.DataFrame, prediction_folder: Optional[Path] = None,model_info:Dict[str,Any]=None) -> str:
        """Generate detailed prediction report in both HTML and Markdown formats using specialized generators."""
        try:
            print("开始生成预测报告")
            html_report_path = ""
            md_report_path = ""
            
            if prediction_folder:
                # Use specialized generators for file-based approach
                from .html_report_generator import HTMLReportGenerator
                # from .academic_report_generator import AcademicReportGenerator
                
                # Generate HTML report using HTMLReportGenerator
                html_generator = HTMLReportGenerator()
                html_report_path = html_generator.generate_prediction_report_from_folder(prediction_folder,model_info)
                print(">>>>>> html_report_path",html_report_path)
                # Generate Markdown report using AcademicReportGenerator
                # md_generator = AcademicReportGenerator()
                # md_report_path = md_generator.generate_prediction_experiment_report_from_folder(prediction_folder,model_info)
                
                logger.info(f"Prediction reports generated via specialized generators: {html_report_path}")
                return html_report_path if html_report_path else ""
            else:
                # Fallback for cases without prediction folder
                report_dir = Path("prediction_reports")
                report_dir.mkdir(exist_ok=True)
                html_report_path = report_dir / f"prediction_report_{results['prediction_id']}.html"
                md_report_path = report_dir / f"prediction_experiment_report_{results['prediction_id']}.md"
                logger.warning("Generating reports without prediction folder - specialized generators require saved files")
                return str(html_report_path)
            
        except Exception as e:
            logger.error(f"Failed to generate prediction report: {str(e)}")
            return ""
    
    
    def _format_feature_list_legacy(self, features: List[str]) -> str:
        """Format feature list for markdown."""
        if len(features) <= 10:
            return "`" + "`, `".join(features) + "`"
        else:
            first_five = features[:5]
            last_two = features[-2:]
            return "`" + "`, `".join(first_five) + "`, ..., `" + "`, `".join(last_two) + "`"
    
    def _calculate_prediction_statistics_legacy(self, predictions: List, task_type: str, target_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Calculate comprehensive prediction statistics."""
        if not predictions:
            return {}
        
        predictions_array = np.array(predictions)
        
        if task_type == 'regression':
            if predictions_array.ndim == 1:
                # Single target regression
                return {
                    'mean': float(np.mean(predictions_array)),
                    'std': float(np.std(predictions_array)),
                    'min': float(np.min(predictions_array)),
                    'max': float(np.max(predictions_array)),
                    'range': float(np.max(predictions_array) - np.min(predictions_array)),
                    'median': float(np.median(predictions_array)),
                    'q25': float(np.percentile(predictions_array, 25)),
                    'q75': float(np.percentile(predictions_array, 75))
                }
            else:
                # Multi-target regression
                stats = {}
                n_targets = predictions_array.shape[1]
                for i in range(n_targets):
                    target_preds = predictions_array[:, i]
                    # Use real target name if available, otherwise fallback to generic name
                    if target_names and len(target_names) == n_targets:
                        target_key = target_names[i]
                    else:
                        target_key = f'target_{i+1}'
                    
                    stats[target_key] = {
                        'mean': float(np.mean(target_preds)),
                        'std': float(np.std(target_preds)),
                        'min': float(np.min(target_preds)),
                        'max': float(np.max(target_preds)),
                        'range': float(np.max(target_preds) - np.min(target_preds)),
                        'median': float(np.median(target_preds)),
                        'q25': float(np.percentile(target_preds, 25)),
                        'q75': float(np.percentile(target_preds, 75))
                    }
                return stats
        else:
            # Classification statistics
            from collections import Counter
            class_counts = Counter(predictions)
            total = len(predictions)
            return {
                'class_distribution': dict(class_counts),
                'unique_classes': len(class_counts),
                'most_common_class': class_counts.most_common(1)[0] if class_counts else None,
                'total_predictions': total
            }
    
    def _format_prediction_statistics_md_legacy(self, stats: Dict[str, Any], task_type: str, target_names: List[str]) -> str:
        """Format prediction statistics for markdown."""
        if not stats:
            return "No prediction statistics available."
        
        if task_type == 'regression':
            if len(target_names) == 1:
                # Single target regression
                return f"""
#### Single Target Prediction Statistics

**Target: {target_names[0]}**

| Statistic | Value |
|-----------|-------|
| Mean Prediction | {stats['mean']:.6f} |
| Standard Deviation | {stats['std']:.6f} |
| Minimum Prediction | {stats['min']:.6f} |
| Maximum Prediction | {stats['max']:.6f} |
| Prediction Range | {stats['range']:.6f} |
| Median | {stats['median']:.6f} |
| 25th Percentile | {stats['q25']:.6f} |
| 75th Percentile | {stats['q75']:.6f} |
"""
            else:
                # Multi-target regression
                md = "\n#### Multi-Target Prediction Statistics\n\n"
                for target_name in target_names:
                    if target_name in stats:
                        target_stats = stats[target_name]
                        md += f"**Target: {target_name}**\n\n"
                        md += "| Statistic | Value |\n"
                        md += "|-----------|-------|\n"
                        md += f"| Mean Prediction | {target_stats['mean']:.6f} |\n"
                        md += f"| Standard Deviation | {target_stats['std']:.6f} |\n"
                        md += f"| Minimum Prediction | {target_stats['min']:.6f} |\n"
                        md += f"| Maximum Prediction | {target_stats['max']:.6f} |\n"
                        md += f"| Prediction Range | {target_stats['range']:.6f} |\n"
                        md += f"| Median | {target_stats['median']:.6f} |\n\n"
                return md
        else:
            # Classification statistics
            md = "\n#### Classification Prediction Statistics\n\n"
            md += "| Statistic | Value |\n"
            md += "|-----------|-------|\n"
            md += f"| Total Predictions | {stats['total_predictions']:,} |\n"
            md += f"| Unique Classes | {stats['unique_classes']} |\n"
            
            if stats['most_common_class']:
                most_common = stats['most_common_class']
                md += f"| Most Common Class | {most_common[0]} ({most_common[1]} predictions) |\n"
            
            md += "\n**Class Distribution:**\n\n"
            md += "| Class | Count | Percentage |\n"
            md += "|-------|-------|------------|\n"
            
            total = stats['total_predictions']
            for class_label, count in sorted(stats['class_distribution'].items()):
                percentage = (count / total) * 100 if total > 0 else 0
                md += f"| {class_label} | {count} | {percentage:.1f}% |\n"
            
            return md
    
    def _analyze_confidence_scores_legacy(self, confidence_scores: List) -> Dict[str, Any]:
        """Analyze confidence scores and return statistics."""
        if not confidence_scores:
            return {}
        
        # Handle both single values and arrays
        if isinstance(confidence_scores[0], (list, np.ndarray)):
            # Multi-target confidence scores - take mean across targets
            flat_scores = [np.mean(score) for score in confidence_scores]
        else:
            flat_scores = confidence_scores
        
        scores_array = np.array(flat_scores)
        total_count = len(scores_array)
        
        high_count = np.sum(scores_array >= 0.8)
        medium_count = np.sum((scores_array >= 0.5) & (scores_array < 0.8))
        low_count = np.sum(scores_array < 0.5)
        
        return {
            'mean': float(np.mean(scores_array)),
            'std': float(np.std(scores_array)),
            'min': float(np.min(scores_array)),
            'max': float(np.max(scores_array)),
            'high_count': int(high_count),
            'medium_count': int(medium_count),
            'low_count': int(low_count),
            'high_pct': (high_count / total_count) * 100 if total_count > 0 else 0,
            'medium_pct': (medium_count / total_count) * 100 if total_count > 0 else 0,
            'low_pct': (low_count / total_count) * 100 if total_count > 0 else 0
        }
    
    def _format_single_prediction(self, prediction: np.ndarray, task_type: str) -> Union[float, int, List[float], List[int]]:
        """Format single prediction result based on task type and prediction shape."""
        try:
            if task_type == 'classification':
                # Classification: return integer class
                if prediction.ndim == 0:  # scalar
                    return int(prediction)
                elif prediction.shape == (1,):  # single element array
                    return int(prediction[0])
                else:  # multi-output classification (shouldn't happen with single prediction)
                    return [int(p) for p in prediction]
            else:
                # Regression: handle both single and multi-target
                if prediction.ndim == 0:  # scalar
                    return float(prediction)
                elif prediction.shape == (1,):  # single element array
                    return float(prediction[0])
                else:  # multi-target regression
                    return [float(p) for p in prediction]
        except Exception as e:
            logger.warning(f"Failed to format prediction: {e}, returning as-is")
            return prediction.tolist() if hasattr(prediction, 'tolist') else prediction
    
    def _is_batch_input(self, feature_values: Union[List, Dict]) -> bool:
        """Determine if input represents batch prediction."""
        if isinstance(feature_values, dict):
            return False  # Single sample as dict
        elif isinstance(feature_values, list):
            if not feature_values:
                return False
            # Check if first element is also a list/dict (batch) or scalar (single)
            first_element = feature_values[0]
            if isinstance(first_element, (list, dict)):
                return True  # Batch: [[1,2,3], [4,5,6]] or [{'a':1}, {'a':4}]
            else:
                return False  # Single: [1, 2, 3]
        return False
    
    def _prepare_dataframe_for_preprocessing(
        self, 
        feature_values: Union[List, Dict], 
        feature_names: Optional[List[str]], 
        expected_features: List[str], 
        is_batch: bool
    ) -> pd.DataFrame:
        """Prepare DataFrame for preprocessing from various input formats."""
        if is_batch:
            # Batch prediction
            if isinstance(feature_values[0], dict):
                # List of dicts: [{'feature1': 1, 'feature2': 2}, ...]
                df = pd.DataFrame(feature_values)
            else:
                # List of lists: [[1, 2, 3], [4, 5, 6], ...]
                if feature_names is None:
                    feature_names = expected_features
                if len(feature_values[0]) != len(feature_names):
                    raise ValueError(f"Number of feature values ({len(feature_values[0])}) doesn't match feature names ({len(feature_names)})")
                df = pd.DataFrame(feature_values, columns=feature_names)
        else:
            # Single prediction
            if isinstance(feature_values, dict):
                # Single dict: {'feature1': 1, 'feature2': 2}
                df = pd.DataFrame([feature_values])
            else:
                # Single list: [1, 2, 3]
                if feature_names is None:
                    feature_names = expected_features
                if len(feature_values) != len(feature_names):
                    raise ValueError(f"Number of feature values ({len(feature_values)}) doesn't match feature names ({len(feature_names)})")
                df = pd.DataFrame([dict(zip(feature_names, feature_values))])
        
        # Ensure column order matches expected features
        df = df[expected_features]
        
        # Convert columns to appropriate types to prevent preprocessing errors
        df = self._convert_column_types(df)
        
        return df
    
    def _convert_column_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert DataFrame columns to appropriate types to prevent preprocessing issues."""
        df_converted = df.copy()
        
        for col in df_converted.columns:
            try:
                # Try to convert to numeric first
                numeric_series = pd.to_numeric(df_converted[col], errors='coerce')
                
                # If all values can be converted to numeric (no NaN introduced), it's numeric
                if not numeric_series.isna().any():
                    df_converted[col] = numeric_series
                else:
                    # Keep as object/string for categorical processing
                    df_converted[col] = df_converted[col].astype(str)
            except:
                # If conversion fails, keep as string
                df_converted[col] = df_converted[col].astype(str)
        
        return df_converted
    
    def _enforce_training_data_types(self, df: pd.DataFrame, preprocessor: 'DataPreprocessor') -> pd.DataFrame:
        """Enforce data types to match training-time configuration."""
        df_typed = df.copy()
        
        # Get preprocessing configuration
        config = preprocessor.preprocessing_config
        numerical_features = config.get('numerical_features', [])
        categorical_features = config.get('categorical_features', [])
        
        # Ensure numerical features are numeric
        for col in numerical_features:
            if col in df_typed.columns:
                try:
                    df_typed[col] = pd.to_numeric(df_typed[col], errors='coerce')
                except Exception as e:
                    logger.warning(f"Failed to convert column '{col}' to numeric: {e}")
        
        # Ensure categorical features are strings/objects
        for col in categorical_features:
            if col in df_typed.columns:
                try:
                    df_typed[col] = df_typed[col].astype(str)
                except Exception as e:
                    logger.warning(f"Failed to convert column '{col}' to string: {e}")
        
        return df_typed
    
    def _prepare_feature_array_batch(
        self, 
        feature_values: Union[List, Dict], 
        feature_names: Optional[List[str]], 
        expected_features: List[str], 
        is_batch: bool
    ) -> np.ndarray:
        """Prepare feature array for batch or single predictions without preprocessing."""
        if is_batch:
            # Batch prediction
            if isinstance(feature_values[0], dict):
                # List of dicts: [{'feature1': 1, 'feature2': 2}, ...]
                X = []
                for sample in feature_values:
                    missing_features = set(expected_features) - set(sample.keys())
                    if missing_features:
                        raise ValueError(f"Missing required features: {missing_features}")
                    X.append([sample[feature] for feature in expected_features])
                return np.array(X)
            else:
                # List of lists: [[1, 2, 3], [4, 5, 6], ...]
                X = np.array(feature_values)
                if X.shape[1] != len(expected_features):
                    raise ValueError(f"Expected {len(expected_features)} features, got {X.shape[1]}")
                return X
        else:
            # Single prediction - use existing method and reshape
            X = self._prepare_feature_array(feature_values, feature_names, expected_features)
            return X.reshape(1, -1)
    

    def _format_predictions(
        self, 
        predictions: np.ndarray, 
        task_type: str, 
        is_batch: bool
    ) -> Union[float, int, List[float], List[int], List[List[float]], List[List[int]]]:
        """Format predictions based on task type and batch status."""
        try:
            if task_type == 'classification':
                # Classification predictions
                if is_batch:
                    if predictions.ndim == 1:
                        return [int(p) for p in predictions]
                    else:
                        # Multi-output classification
                        return [[int(p) for p in sample] for sample in predictions]
                else:
                    # Single prediction
                    if predictions.ndim == 0 or np.isscalar(predictions):
                        return int(predictions)
                    elif predictions.shape == (1,):
                        return int(predictions[0])
                    else:
                        return [int(p) for p in predictions]
            else:
                # Regression predictions
                if is_batch:
                    if predictions.ndim == 1:
                        # Single target batch
                        return [float(p) for p in predictions]
                    else:
                        # Multi-target batch
                        return [[float(p) for p in sample] for sample in predictions]
                else:
                    # Single prediction
                    if predictions.ndim == 0 or np.isscalar(predictions):
                        return float(predictions)
                    elif predictions.shape == (1,):
                        return float(predictions[0])
                    else:
                        # Multi-target single prediction
                        return [float(p) for p in predictions]
                        
        except Exception as e:
            logger.debug(f"Using fallback for prediction formatting due to: {e}")
            # Fallback: use tolist() which handles most numpy array formats
            return predictions.tolist() if hasattr(predictions, 'tolist') else predictions 