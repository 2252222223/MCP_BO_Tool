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
from .active_learning import ActiveLearningEngine
from starlette.requests import Request
from starlette.responses import PlainTextResponse
# Initialize logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize MCP server with detailed instructions
mcp = FastMCP(
    name="机器学习与贝叶斯优化工具",
    instructions="""
    这是一个综合性的机器学习服务器，提供随机森林回归、高斯过程回归和主动学习功能。
    
    可用工具:
    1. train_random_forest - 训练随机森林回归模型（支持多目标回归）
    2. train_classification_forest - 训练分类随机森林模型
    3. predict_from_file - 从数据文件进行批量预测
    4. predict_from_values - 从特征值进行实时预测
    5. analyze_feature_importance - 分析已训练模型的特征重要性
    6. list_models - 列出所有可用的已训练模型
    7. get_model_info - 获取特定模型的详细信息
    8. delete_model - 删除已训练的模型
    9. train_gp_model - 训练高斯过程回归模型（单目标或多目标）
    10. active_learning_evaluation - 基于已训练的GP模型进行主动学习评估
    """
)
# Initialize engines
root_dir = Path("./trained_models")
training_engine = TrainingEngine("trained_models")  # Placeholder
gp_training_engine = TrainingEngine("trained_models") # Renamed to avoid conflict with FastMCP
prediction_engine = PredictionEngine("trained_models") if 'PredictionEngine' in globals() else None
model_manager = ModelManager("trained_models")
active_learning_engine = ActiveLearningEngine("trained_models")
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
        note: If it is multi-objective optimization, only maximization is supported. If minimization is required for a particular objective dimension, please multiply the corresponding target dimension in the training set by -1.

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
        model_id="7a478dd0-0a43-4407-956e-3bdfa891a827",
        feature_values=[[35,80,130,80],
        [20,35,110,2100],
        [30,75,105,1600]],
        ))
    print(result)


@mcp.tool()
async def active_learning_evaluation(
    model_id: str,
    acquisition_function: str,
    candidate_space: Union[List[List[float]], str],
    feature_names: Optional[List[str]] = None,
    optimization_direction: str = "max",
    beta: float = 0.1,
    reference_point: Optional[List[float]] = None,
    top_k: Optional[int] = 10,
    random_selection_ratio: Optional[float] = 0.3,
    random_selection_count: Optional[int] = None,
    enable_random_selection: Optional[bool] = None,
    save_results: bool = True,
    output_dir: Optional[str] = None,
    knowledge_enhanced_reasoning: bool = False,
    background_description: Optional[str] = None
) -> Dict[str, Any]:
    """
   This tool is used to evaluate the performance of the trained model using active learning.
    
    Args:
        model_id: Unique identifier of the trained model  
        acquisition_function: Name of the acquisition function ("EI", "UCB", "PI", "qEHVI", "qNEHVI", "qLogNEHVI")  
        candidate_space: Candidate space data, can be a 2D list or a CSV file path  
        feature_names: List of feature names (if candidate_space is a list and has no column names)  
        optimization_direction: Optimization direction ("max" or "min"). For multi-objective optimization, only "max" is supported.
        beta: Exploration parameter for the UCB acquisition function  
        reference_point: Reference point for multi-objective optimization  
        top_k: Return the top-k best candidate points, None means return all
        random_selection_ratio: Ratio of top candidates to consider for random selection (default: 0.3 = top 30%)
        random_selection_count: Number of candidates to randomly select from top ratio (default: same as top_k)
        enable_random_selection: Whether to enable random selection (default: auto-enable when candidates > 100)
        save_results: Whether to save the results  
        output_dir: Custom output directory
        knowledge_enhanced_reasoning: Whether to enable knowledge-enhanced reasoning using LLM (default: False)
        background_description: Background description for the domain/problem context (required when knowledge_enhanced_reasoning=True)
        
    Returns:
        A dictionary containing sorted candidate points, predicted values, uncertainties, and acquisition function scores
    """
    try:
        logger.info(f"Starting active learning evaluation, model: {model_id}, acquisition function: {acquisition_function}")
        

        
        # 在执行器中运行主动学习评估
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: active_learning_engine.active_learning_evaluation(
                model_id=model_id,
                acquisition_function=acquisition_function,
                candidate_space=candidate_space,
                feature_names=feature_names,
                optimization_direction=optimization_direction,
                beta=beta,
                reference_point=reference_point,
                top_k=top_k,
                random_selection_ratio=random_selection_ratio,
                random_selection_count=random_selection_count,
                enable_random_selection=enable_random_selection,
                save_results=save_results,
                output_dir=output_dir,
                knowledge_enhanced_reasoning=knowledge_enhanced_reasoning,
                background_description=background_description
            )
        )
        
        logger.info("主动学习评估完成")
        return result
        
    except Exception as e:
        error_msg = f"主动学习评估失败: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return {"error": error_msg, "traceback": traceback.format_exc()}


def test_train_gp_model():
    # data_source = "/Users/ysl/Documents/Data/SLM.xls"
    # data_source = "/Users/ysl/Documents/Data/train_data.csv"
    data_source = "/Users/ysl/Documents/Data/multi_objective_train_data.csv"
    result = asyncio.run(train_gp_model(
        data_source=data_source,
        target_dimension=2,
    ))
    print(result)


def test_active_learning_evaluation():
    result = asyncio.run(active_learning_evaluation(
        model_id="b5be4803-e5c0-4c80-a02e-22ce03f2064a",
        acquisition_function="qLogEHVI",
        optimization_direction="max",
        candidate_space="/Users/ysl/Documents/Data/multi_objective_candidate_space.csv",
        top_k=20,
        enable_random_selection=False,
    ))
    # print(result)
if __name__ == "__main__":
    test_active_learning_evaluation()


    