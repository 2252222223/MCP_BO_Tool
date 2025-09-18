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
import argparse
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
import re

# FastMCP import
from fastmcp import FastMCP
from fastmcp.context import Context
from .training import TrainingEngine
from .prediction import PredictionEngine
from .model_manager import ModelManager
from .active_learning import ActiveLearningEngine
from .seed_selection import SeedSelector
from .config import BASE_URL
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def convert_numpy_to_serializable(obj):
    """
    递归转换numpy数据类型为JSON可序列化的Python原生类型

    Args:
        obj: 需要转换的对象

    Returns:
        转换后的对象
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_serializable(item) for item in obj]
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    else:
        return obj

def get_user_models_dir(user_id: Optional[str] = None) -> str:
    """
    Get user-specific models directory with security cleaning.

    Args:
        user_id: User identifier from MCP context

    Returns:
        Path to user's models directory
    """
    if user_id is None or user_id.strip() == "":
        user_id = "default"

    # Clean user ID to prevent path traversal attacks
    user_id = re.sub(r'[^\w\-_]', '_', user_id)

    user_dir = Path("trained_models") / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    return str(user_dir)

def get_user_id(ctx: Optional[Context] = None) -> Optional[str]:
    """
    Extract user ID from MCP context.

    Args:
        ctx: MCP context containing request headers

    Returns:
        User ID or None if not found
    """
    if ctx is not None and hasattr(ctx, 'request_context') and ctx.request_context is not None:
        if hasattr(ctx.request_context, 'request') and ctx.request_context.request is not None:
            return ctx.request_context.request.headers.get("user_id", None)
    return None

# Initialize MCP server with detailed instructions
mcp = FastMCP(
    name="BO-MCP-Tool",
    instructions="""
    This is a Bayesian Optimization MCP Tool, providing Gaussian Process Regression and Active Learning functionality.
    
    Available tools:
    1. train_gp_model - Train a Gaussian Process regression model (single or multi-objective)
    2. active_learning_evaluation - Select candidate points from a large candidate space using Gaussian Process regression model
    3. select_initial_seeds - Select initial seeds from a large candidate space
    4. predict_from_file_gp - Batch prediction from data file using Gaussian Process regression model
    5. predict_from_values_gp - Real-time prediction from feature values using Gaussian Process regression model
    7. list_gp_models - List all available trained models
    8. get_gp_model_info - Get detailed information of a specific model
    9. delete_gp_model - Delete trained model
    """
)
# Global variables removed for multi-user support
# Now each function creates user-specific instances as needed
base_url = BASE_URL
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
    ctx: Context = None,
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

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific training engine
        user_training_engine = TrainingEngine(user_models_dir)

        # Run synchronous heavy computation in executor to keep event loop free
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_training_engine.train_gp_model(
                data_source=data_source,
                target_dimension=target_dimension,
                validate_data=validate_data,
                save_model=save_model,
                scaling_method=scaling_method,
            )
        )
        logger.info("GP model training completed successfully")
        return convert_numpy_to_serializable(result)

    except Exception as e:
        error_msg = f"GP training failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})

@mcp.tool()
async def predict_from_file_gp(
    model_id: str,
    data_source: str,
    output_path: Optional[str] = None,
    include_confidence: bool = True,
    generate_report: bool = True,
    ctx: Context = None,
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

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific prediction engine
        user_prediction_engine = PredictionEngine(user_models_dir)

        # Run prediction in executor to avoid blocking
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_prediction_engine.predict_from_file(
                model_id=model_id,
                data_source=data_source,
                output_path=output_path,
                include_confidence=include_confidence,
                generate_report=generate_report
            )
        )

        logger.info("Batch prediction completed successfully")
        return convert_numpy_to_serializable(result)
        
    except Exception as e:
        error_msg = f"Batch prediction failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})

@mcp.tool()
async def predict_from_values_gp(
    model_id: str,
    feature_values: Union[List[float], List[List[float]], Dict[str, float], List[Dict[str, float]]],
    feature_names: Optional[List[str]] = None,
    include_confidence: bool = True,
    save_intermediate_files: bool = True,
    generate_report: bool = True,
    output_path: Optional[str] = None,
    ctx: Context = None,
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

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific prediction engine
        user_prediction_engine = PredictionEngine(user_models_dir)

        # Run prediction in executor to avoid blocking
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_prediction_engine.predict_from_values(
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
        return convert_numpy_to_serializable(result)
        
    except Exception as e:
        error_msg = f"Real-time prediction failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})


@mcp.tool()
async def list_gp_models(ctx: Context = None) -> List[Dict[str, Any]]:
    """
    List all available trained models.
    
    Returns:
        List of model information including IDs, names, and metadata
    """
    try:
        logger.info("Listing all available models")

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific model manager
        user_model_manager = ModelManager(user_models_dir)

        # Run in executor to avoid blocking
        models = await asyncio.get_event_loop().run_in_executor(
            None, user_model_manager.list_models
        )

        logger.info(f"Found {len(models)} available models")
        return convert_numpy_to_serializable(models)
        
    except Exception as e:
        error_msg = f"Failed to list models: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})

@mcp.tool()
async def get_gp_model_info(model_id: str, ctx: Context = None) -> Dict[str, Any]:
    """
    Get detailed information about a specific model.
    
    Args:
        model_id: Unique identifier for the model
        
    Returns:
        Detailed model information including performance metrics and metadata
    """
    try:
        logger.info(f"Getting information for model: {model_id}")

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific model manager
        user_model_manager = ModelManager(user_models_dir)

        # Run in executor to avoid blocking
        model_info = await asyncio.get_event_loop().run_in_executor(
            None, user_model_manager.get_model_info, model_id
        )

        logger.info("Model information retrieved successfully")
        return convert_numpy_to_serializable(model_info)
        
    except Exception as e:
        error_msg = f"Failed to get model info: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})

@mcp.tool()
async def delete_gp_model(model_id: str, ctx: Context = None) -> Dict[str, Any]:
    """
    Delete a trained model.
    
    Args:
        model_id: Unique identifier for the model to delete
        
    Returns:
        Deletion status and information
    """
    try:
        logger.info(f"Deleting model: {model_id}")

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific model manager
        user_model_manager = ModelManager(user_models_dir)

        # Run in executor to avoid blocking
        result = await asyncio.get_event_loop().run_in_executor(
            None, user_model_manager.delete_model, model_id
        )

        if result.get('success', False):
            logger.info("Model deleted successfully")
        else:
            logger.warning(f"Model deletion failed: {result.get('error', 'Unknown error')}")

        return convert_numpy_to_serializable(result)
        
    except Exception as e:
        error_msg = f"Failed to delete model: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})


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
    background_description: Optional[str] = None,
    ctx: Context = None,
) -> Dict[str, Any]:
    """
    This tool leverages a pre-trained Gaussian Process (GP) model to predict outcomes and quantify uncertainty (e.g., confidence intervals) for candidate points in an unknown search space. It then uses an acquisition function to intelligently select the most promising candidates for evaluation.
    On top of this, the “knowledge_enhanced_reasoning“ component further refines the selection by invoking a Large Language Model (LLM). The LLM applies its semantic understanding and domain knowledge to re-rank or filter the GP-recommended candidates, improving the reasonableness and intelligence of the final decision.
    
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

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific active learning engine
        user_active_learning_engine = ActiveLearningEngine(user_models_dir)

        # 在执行器中运行主动学习评估
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_active_learning_engine.active_learning_evaluation(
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
        return convert_numpy_to_serializable(result)
        
    except Exception as e:
        error_msg = f"主动学习评估失败: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})


@mcp.tool()
async def select_initial_seeds(
    candidate_space: Union[str, List[List[float]]],
    feature_names: Optional[List[str]] = None,
    k_range: Optional[List[int]] = None,
    optimization_method: str = "elbow",
    scaling_method: str = "standard",
    selection_method: str = "random",
    save_results: bool = True,
    output_dir: Optional[str] = None,
    generate_visualization: bool = True,
    ctx: Context = None,
) -> Dict[str, Any]:
    """
    This tool is used to select initial data seeds from a large candidate space for Bayesian optimization.

    This tool uses K-means clustering and elbow/silhouette methods to determine the optimal number of clusters, and then selects representative seed points from each cluster.
    This is useful for initial seed selection in Bayesian optimization, ensuring that seed points are evenly distributed across the candidate space.
    
    Features:
    - Automatic optimal cluster number determination using elbow method or silhouette analysis
    - Multiple data input formats (file paths, 2D arrays)
    - Flexible seed selection strategies (closest/farthest from centroid, random)
    - Comprehensive output including CSV files, JSON reports, and visualizations
    - SSE (Sum of Squared Errors) analysis plots showing clustering quality trends
    - Professional HTML reports with statistics, visualizations, and detailed analysis (in English)
    - Automatic results archiving for easy download and distribution
    
    Args:
        candidate_space: Candidate space data, can be a file path or a 2D list
        feature_names: List of feature names (required if candidate_space is a list)
        k_range: K value search range [min_k, max_k], default is [2, 20]
        optimization_method: Optimization method for determining optimal K ("elbow" elbow method or "silhouette" silhouette method)
        scaling_method: Data scaling method ("standard" standardization or "minmax" min-max scaling)
        selection_method: Seed selection method ("closest_to_centroid" closest to centroid, "farthest_from_centroid" farthest from centroid, "random" random selection)
        save_results: Whether to save the results file
        output_dir: Custom output directory
        generate_visualization: Whether to generate visualization charts including SSE plots and HTML reports
        
    Returns:
        A dictionary containing selected seed points, cluster information, SSE analysis, and file paths including HTML report
    """
    try:
        logger.info(f"Starting seed selection, candidate space type: {type(candidate_space)}")

        # Get user-specific directory
        user_id = get_user_id(ctx)
        user_models_dir = get_user_models_dir(user_id)

        # Create user-specific seed selector
        user_seed_selector = SeedSelector(user_models_dir)

        # Process k_range parameter
        if k_range is None:
            k_range = (2, 20)
        else:
            if len(k_range) != 2:
                raise ValueError("k_range must contain two elements: [min_k, max_k]")
            k_range = tuple(k_range)

        # 在执行器中运行种子选择
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_seed_selector.select_seeds(
                candidate_space=candidate_space,
                feature_names=feature_names,
                k_range=k_range,
                optimization_method=optimization_method,
                scaling_method=scaling_method,
                selection_method=selection_method,
                save_results=save_results,
                output_dir=output_dir,
                generate_visualization=generate_visualization
            )
        )

        logger.info("种子选择完成")
        return convert_numpy_to_serializable(result)
        
    except Exception as e:
        error_msg = f"种子选择失败: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return convert_numpy_to_serializable({"error": error_msg, "traceback": traceback.format_exc()})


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
        model_id="431793a2-89e3-40ae-b68f-e4eb585fddae",
        acquisition_function="qLogEHVI",
        optimization_direction="max",
        candidate_space="/Users/ysl/Documents/Data/multi_objective_candidate_space.csv",
        top_k=20,
        enable_random_selection=False,
        # knowledge_enhanced_reasoning=True,
        # background_description="""
        # 这是一个数字游戏，通过给定的x1，x2，x,3,需要能够找到最大值y1与y2，这两个值都是越大越好，但可能会存在拮抗关系，需要找到一个平衡点。
        # """
    ))
    # print(result)


def test_select_initial_seeds():
    """测试种子选择功能"""
    # 使用现有的多目标候选空间文件进行测试
    result = asyncio.run(select_initial_seeds(
        candidate_space="./data_10000.csv",
        k_range=[2, 20],
        optimization_method="elbow",
        scaling_method="standard",
        selection_method="random",
        save_results=True,
        generate_visualization=True
    ))
    print(result)
    print("种子选择测试结果:")
    print(f"会话ID: {result.get('session_id', 'N/A')}")
    print(f"最优聚类数: {result.get('optimal_k', 'N/A')}")
    print(f"总候选点数: {result.get('total_candidates', 'N/A')}")
    print(f"选择的种子数: {result.get('selected_seeds_count', 'N/A')}")
    print(f"聚类分布: {result.get('cluster_distribution', 'N/A')}")
    
    if 'seeds_csv_path' in result:
        print(f"种子点文件保存至: {result['seeds_csv_path']}")
    if 'visualization_path' in result:
        print(f"可视化图表保存至: {result['visualization_path']}")
    
    return result

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Amap MCP Server")
    parser.add_argument('transport', nargs='?', default='stdio', choices=['stdio', 'sse', 'streamable-http'],
                        help='Transport type (stdio, sse, or streamable-http)')
    args = parser.parse_args()
    
    # Run the MCP server with the specified transport
    mcp.run(transport=args.transport)


    