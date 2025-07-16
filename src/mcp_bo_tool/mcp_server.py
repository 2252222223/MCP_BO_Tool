# pyright: reportGeneralTypeIssues=false
# pyright: reportOptionalMemberAccess=false  
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
"""
MCP Server for BO Tool

This module implements the MCP server using FastMCP and provides 8 core tool functions:
1. train_random_forest - Multi-target regression model training with comprehensive scoring metrics
2. train_gp_model - Train a Gaussian Process regression model (single or multi-objective)
3. predict_from_file - Batch prediction from file
4. predict_from_values - Real-time prediction from values
5. analyze_feature_importance - Feature importance analysis
6. list_models - List all trained models
7. get_model_info - Get model detailed information
8. delete_model - Delete trained model

9. train_gp_model - Train a Gaussian Process regression model (single or multi-objective)
"""

import logging
import traceback
import asyncio
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import pandas as pd
import json,uuid
import numpy as np
import asyncio
from datetime import datetime
import zipfile
import os

# FastMCP import
from mcp.server import FastMCP

# Internal modules
# --- Local tool imports ---
# training for random forest (stubbed for now)
from .training import TrainingEngine
# prediction & feature importance engines (may be implemented later)
from .prediction import PredictionEngine
from .feature_importance import  FeatureImportanceAnalyzer
from .model_manager import ModelManager
# new GP training engine - now integrated into TrainingEngine
# from .gp_training import GPTrainingEngine
from .data_validator import DataValidator
from starlette.requests import Request
from starlette.responses import PlainTextResponse
# Initialize logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize MCP server with detailed instructions
mcp = FastMCP(
    name="Random Forest Regression Tool",
    instructions="""
    This is a comprehensive Machine Learning server providing Random Forest regression capabilities.
    
    Available tools:
    1. train_random_forest - Train a Random Forest regression model (supports multi-target regression)
    2. train_classification_forest - Train a classification Random Forest model
    3. predict_from_file - Make batch predictions from a data file
    4. predict_from_values - Make real-time predictions from feature values
    5. analyze_feature_importance - Analyze feature importance of a trained model
    6. list_models - List all available trained models
    7. get_model_info - Get detailed information about a specific model
    8. delete_model - Delete a trained model
    
    9. train_gp_model - Train a Gaussian Process regression model (single or multi-objective)
    """
)
# Initialize engines
root_dir = Path("./trained_models")
training_engine = TrainingEngine("trained_models")  # Placeholder
gp_training_engine = TrainingEngine("trained_models") # Renamed to avoid conflict with FastMCP
prediction_engine = PredictionEngine("trained_models") if 'PredictionEngine' in globals() else None
model_manager = ModelManager("trained_models")
base_url = "http://localhost:8080"
# @mcp.custom_route("/hello/{name}", methods=["GET"])
# async def simple_hello(request: Request) -> PlainTextResponse:
#     name = request.path_params["name"]
#     return PlainTextResponse(f"Hello, {name}!")


@mcp.tool()
async def train_gp_model(
    data_source: str,
    target_dimension: int = 1,
    validate_data: bool = True,
    save_model: bool = True,
    scaling_method: str = "standard",
) -> Dict[str, Any]:
    """Train a Gaussian-Process regression model (single/multi-objective).

    Args:
        data_source: Path to training data file (CSV, Excel, etc.)
        target_dimension: Number of target columns (taken from end of file)
        validate_data: Whether to run data validation
        save_model: Whether to persist the trained model
        scaling_method: Feature scaling method ('standard', ...)

    Returns:
        Dictionary with training result and metadata
    """
    try:
        logger.info(f"Training GP model from: {data_source}")

        # Run synchronous heavy computation in executor to keep event loop free
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: training_engine.train_gp_model(
                data_source=data_source,
                target_dimension=target_dimension,
                validate_data=validate_data,
                save_model=save_model,
                scaling_method=scaling_method,
            )
        )
        logger.info("GP model training completed successfully")
        return result

    except Exception as e:
        error_msg = f"GP training failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}

@mcp.tool()
async def predict_from_file(
    model_id: str,
    data_source: str,
    output_path: Optional[str] = None,
    include_confidence: bool = True,
    generate_report: bool = True
) -> Dict[str, Any]:
    """
    Make batch predictions from a data file.
    
    Args:
        model_id: Unique identifier for the trained model
        data_source: Path to prediction data file (CSV, Excel, etc.)
        output_path: Path to save prediction results (if None, uses default)
        include_confidence: Whether to include confidence scores
        generate_report: Whether to generate detailed report
        
    Returns:
        Prediction results and analysis
    """
    try:
        logger.info(f"Making batch predictions with model {model_id} from file: {data_source}")
        
        # Run prediction in executor to avoid blocking
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: prediction_engine.predict_from_file(
                model_id=model_id,
                data_source=data_source,
                output_path=output_path,
                include_confidence=include_confidence,
                generate_report=generate_report
            )
        )
        
        logger.info("Batch prediction completed successfully")
        return result
        
    except Exception as e:
        error_msg = f"Batch prediction failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}

@mcp.tool()
async def predict_from_values(
    model_id: str,
    feature_values: Union[List[float], List[List[float]], Dict[str, float], List[Dict[str, float]]],
    feature_names: Optional[List[str]] = None,
    include_confidence: bool = True,
    save_intermediate_files: bool = True,
    generate_report: bool = True,
    output_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Make real-time predictions from feature values with CSV export and reporting.
    
    Supports both single and batch predictions:
    - Single: [1, 2, 3] or {'feature1': 1, 'feature2': 2}
    - Batch: [[1, 2, 3], [4, 5, 6]] or [{'feature1': 1}, {'feature1': 4}]
    
    Args:
        model_id: Unique identifier for the trained model
        feature_values: Feature values in various formats (single or batch)
        feature_names: Names of features (required if feature_values is a list of lists),if not provided, the feature names will be inferred from the model metadata.
        include_confidence: Whether to include confidence scores
        save_intermediate_files: Whether to save CSV files with processed features, predictions, and confidence scores
        generate_report: Whether to generate detailed experiment report
        output_path: Custom output path for prediction files (optional)
        
    Returns:
        Prediction results, CSV file paths, and analysis
    """
    try:
        logger.info(f"Making real-time prediction with model {model_id}")
        
        # Run prediction in executor to avoid blocking
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: prediction_engine.predict_from_values(
                model_id=model_id,
                feature_values=feature_values,
                feature_names=feature_names,
                include_confidence=include_confidence,
                save_intermediate_files=save_intermediate_files,
                generate_report=generate_report,
                output_path=output_path
            )
        )
        
        logger.info("Real-time prediction completed successfully")
        return result
        
    except Exception as e:
        error_msg = f"Real-time prediction failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}


@mcp.tool()
async def list_models() -> List[Dict[str, Any]]:
    """
    List all available trained models.
    
    Returns:
        List of model information including IDs, names, and metadata
    """
    try:
        logger.info("Listing all available models")
        
        # Run in executor to avoid blocking
        models = await asyncio.get_event_loop().run_in_executor(
            None, model_manager.list_models
        )
        
        logger.info(f"Found {len(models)} available models")
        return models
        
    except Exception as e:
        error_msg = f"Failed to list models: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}

@mcp.tool()
async def get_model_info(model_id: str) -> Dict[str, Any]:
    """
    Get detailed information about a specific model.
    
    Args:
        model_id: Unique identifier for the model
        
    Returns:
        Detailed model information including performance metrics and metadata
    """
    try:
        logger.info(f"Getting information for model: {model_id}")
        
        # Run in executor to avoid blocking
        model_info = await asyncio.get_event_loop().run_in_executor(
            None, model_manager.get_model_info, model_id
        )
        
        logger.info("Model information retrieved successfully")
        return model_info
        
    except Exception as e:
        error_msg = f"Failed to get model info: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}

@mcp.tool()
async def delete_model(model_id: str) -> Dict[str, Any]:
    """
    Delete a trained model.
    
    Args:
        model_id: Unique identifier for the model to delete
        
    Returns:
        Deletion status and information
    """
    try:
        logger.info(f"Deleting model: {model_id}")
        
        # Run in executor to avoid blocking
        result = await asyncio.get_event_loop().run_in_executor(
            None, model_manager.delete_model, model_id
        )
        
        if result.get('success', False):
            logger.info("Model deleted successfully")
        else:
            logger.warning(f"Model deletion failed: {result.get('error', 'Unknown error')}")
        
        return result
        
    except Exception as e:
        error_msg = f"Failed to delete model: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}

# Add a health check tool

def test_predict_from_values():
    result = asyncio.run(predict_from_values(
        model_id="a5ca1233-c6b8-4862-bf9e-5d6d50e3a045",
        feature_values=[5.1,3.5,1.4,0.2],
        ))
    print(result)

def test_train_random_forest_regressor():
    data_source = "D:\机械性能整理.xls"
    result = asyncio.run(train_random_forest(
        data_source=data_source,
        target_dimension=6,
        optimize_hyperparameters=True,
        n_trials=50,
        cv_folds=5,
        scoring_metric="MAE",
        validate_data=True,
    ))
    print(result)
def test_train_classification_forest():
    data_source = "D:\鸢尾花多分类数据集.xlsx"
    result = asyncio.run(train_classification_forest(
        data_source=data_source,
        target_dimension= -1,
    ))
    print(result)

def test_gobal_feature_importance():
    result = asyncio.run(analyze_global_feature_importance(
        model_id="6d78b7c6-07ad-4e8a-944b-a29544ac679d",
        analysis_types=["basic", "permutation", "shap"],
    ))
    print(result)
def test_train_gp_model():
    data_source = "/Users/ysl/Documents/Data/SLM.xls"
    result = asyncio.run(train_gp_model(
        data_source=data_source,
        target_dimension=1,
    ))
    print(result)

if __name__ == "__main__":
    test_train_gp_model()


    