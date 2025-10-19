"""
主动学习模块

该模块提供基于高斯过程回归模型的主动学习功能，包括候选点评估、
不确定性量化和获取函数排序。

功能特性:
- 基于已训练模型的主动学习
- 多种获取函数支持 (EI, UCB, PI, qEHVI, qNEHVI)
- 候选空间评估和排序
- 预测值和不确定性量化
- 与现有模型管理系统集成
- 知识增强推理功能
"""

import logging
from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import json
from datetime import datetime
import uuid
from .config import BASE_URL,get_static_url,get_download_url
# BoTorch imports
from botorch.acquisition import ExpectedImprovement, ProbabilityOfImprovement, UpperConfidenceBound
from botorch.acquisition.multi_objective.monte_carlo import (
    qExpectedHypervolumeImprovement,
    qNoisyExpectedHypervolumeImprovement
)
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement,qLogExpectedHypervolumeImprovement
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective import is_non_dominated, infer_reference_point


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 复用现有模块
from .model_manager import ModelManager
from .data_preprocessing import DataPreprocessor  
from .gp_wrapper import GPWrapper
from .prediction import PredictionEngine
from .data_utils import DataProcessor
from .knowledge_enhanced_reasoning import KnowledgeEnhancedReasoning
from .active_learning_report_generator import ActiveLearningReportGenerator
# 配置常量
TKWARGS = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

logger = logging.getLogger(__name__)


class ActiveLearningEngine:
    """
    Active learning engine based on Gaussian process regression
    Features:
    - Load trained GP models
    - Candidate point evaluation and ranking
    - Multiple acquisition functions supported
    - Uncertainty quantification
    - Prediction value calculation
    """
    
    def __init__(self, models_dir: str = "trained_models"):
        """
        Initialize the active learning engine
        
        Args:
            models_dir: Directory to store trained models
        """
        self.models_dir = Path(models_dir)
        self.model_manager = ModelManager(str(models_dir))
        self.prediction_engine = PredictionEngine(str(models_dir))
        self.data_preprocessor = DataPreprocessor()
        self.data_processor = DataProcessor()
        self.knowledge_reasoning = KnowledgeEnhancedReasoning(str(models_dir))
        self.report_generator = ActiveLearningReportGenerator(str(models_dir))
        
        # 支持的获取函数
        self.supported_acquisition_functions = [
            "EI",       # Expected Improvement
            "UCB",      # Upper Confidence Bound  
            "PI",       # Probability of Improvement
            "qEHVI",    # q-Expected Hypervolume Improvement
            "qNEHVI",    # q-Noisy Expected Hypervolume Improvement
            "qLogNEHVI",    # q-Log Noisy Expected Hypervolume Improvement
            "qLogEHVI"    # q-Log Expected Hypervolume Improvement
        ]
        
        logger.info(f"Initialized active learning engine, model directory: {models_dir}")
        logger.info(f"Supported acquisition functions: {self.supported_acquisition_functions}")
    
    def active_learning_evaluation(
        self,
        model_id: str,
        acquisition_function: str,
        candidate_space: Union[np.ndarray, pd.DataFrame, List[List[float]]],
        feature_names: Optional[List[str]] = None,
        optimization_direction: str = "max",
        beta: float = 0.1,
        reference_point: Optional[List[float]] = None,
        top_k: Optional[int] = None,
        random_selection_ratio: Optional[float] = 0.3,
        random_selection_count: Optional[int] = None,
        enable_random_selection: Optional[bool] = None,
        save_results: bool = True,
        output_dir: Optional[str] = None,
        knowledge_enhanced_reasoning: bool = False,
        background_description: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute active learning evaluation
        
        Args:
            model_id: Unique identifier of the trained model
            acquisition_function: Name of the acquisition function ("EI", "UCB", "PI", "qEHVI", "qNEHVI")
            candidate_space: Candidate space data (n_candidates, n_features)
            feature_names: List of feature names
            optimization_direction: Optimization direction ("max" or "min"). For multi-objective optimization, only "max" is supported.
            beta: Exploration parameter for the UCB acquisition function
            reference_point: Reference point for multi-objective optimization
            top_k: Return the top-k best candidate points, None means return all
            random_selection_ratio: Ratio of top candidates to consider for random selection (default: 0.3 = top 30%)
            random_selection_count: Number of candidates to randomly select from top ratio (default: same as top_k)
            enable_random_selection: Whether to enable random selection (default: auto-enable when candidates > 100)
            save_results: Whether to save results
            output_dir: Custom output directory
            knowledge_enhanced_reasoning: Whether to enable knowledge-enhanced reasoning using LLM
            background_description: Background description for the domain/problem context
            
        Returns:
            A dictionary containing predicted values, uncertainties, and ranking results
        """
        try:
            print("--------------------------------")
            print(f"Active learning evaluation - model: {model_id}, acquisition function: {acquisition_function}")
            print("--------------------------------")
            start_time = datetime.now()
            evaluation_id = str(uuid.uuid4())
            
            logger.info(f"Active learning evaluation - model: {model_id}, acquisition function: {acquisition_function}")
            
            # 验证知识增强推理参数
            KnowledgeEnhancedReasoning.validate_parameters(knowledge_enhanced_reasoning, background_description)
            
            # 验证获取函数
            if acquisition_function not in self.supported_acquisition_functions:
                raise ValueError(f"不支持的获取函数: {acquisition_function}. "
                              f"支持的函数: {self.supported_acquisition_functions}")
            
            # 加载模型和元数据
            model, model_info = self._load_model_and_info(model_id)
            target_dimension = model_info.get("target_dimension")
            
            # 验证多目标优化的参数
            if target_dimension > 1 and optimization_direction == "min":
                raise ValueError("多目标优化只支持最大化 (optimization_direction='max')，不支持最小化")
            
            #判断获取函数是否合理
            if target_dimension == 1:
                if acquisition_function in ["qEHVI", "qNEHVI", "qLogEHVI", "qLogNEHVI"]:
                    raise ValueError("单目标优化不能使用qEHVI和qNEHVI")
            else:
                if acquisition_function in ["EI", "PI", "UCB"]:
                    raise ValueError("多目标优化不能使用EI、PI和UCB")

            # 处理候选空间数据
            if isinstance(candidate_space, str):
                # 如果是文件路径，读取文件
                candidate_data = self.data_processor.load_data(candidate_space)
            else:
                # 如果是列表，转换为DataFrame
                candidate_data = candidate_space

            # 保存真正的原始候选空间数据（在任何预处理之前）
            candidate_data_original = candidate_data.copy()

            # 准备候选空间数据
            candidate_data_processed, candidate_feature_names, _ = self._prepare_candidate_space(
                candidate_data, feature_names, model_info, model_id
            )
            
            logger.info(f"候选空间大小: {candidate_data_processed.shape}")
            logger.info(f"特征维度: {candidate_data_processed.shape[1]}")
            
            # 获取模型预测和不确定性
            predictions, uncertainties = self._get_predictions_and_uncertainties(
                model, candidate_data_processed
            )
            
            # 计算获取函数值
            acquisition_scores = self._compute_acquisition_scores(
                model=model,
                candidate_data=candidate_data_processed,
                acquisition_function=acquisition_function,
                model_info=model_info,
                model_id=model_id,
                optimization_direction=optimization_direction,
                beta=beta,
                reference_point=reference_point
            )
            
            # 排序和选择候选点
            sorted_results = self._rank_candidates(
                candidate_data_processed=candidate_data_processed,
                predictions=predictions,
                uncertainties=uncertainties,
                acquisition_scores=acquisition_scores,
                candidate_feature_names=candidate_feature_names,
                model_info=model_info,
                candidate_data_original=candidate_data_original,
                preprocessor=self._load_preprocessing_pipeline(model_id), # Pass preprocessor
                top_k=top_k,
                random_selection_ratio=random_selection_ratio,
                random_selection_count=random_selection_count,
                enable_random_selection=enable_random_selection
            )
            
            # 知识增强推理（如果启用）
            if knowledge_enhanced_reasoning:
                logger.info("开始执行知识增强推理...")
                try:
                    enhanced_results = self.knowledge_reasoning.perform_reasoning(
                        model_id=model_id,
                        current_evaluation_id= evaluation_id,
                        model_info=model_info,
                        sorted_results=sorted_results,
                        background_description= background_description,
                        candidate_feature_names=candidate_feature_names
                    )
                    
                    # 更新sorted_results中的候选点排序
                    sorted_results["llm_ranked_candidates"] = enhanced_results["llm_recommended_candidates"]
                    sorted_results["selection_strategy"] = enhanced_results["selection_strategy"]
                    sorted_results["llm_reasoning"] = enhanced_results["llm_reasoning"]
                    sorted_results["prompt_used"] = enhanced_results["prompt_used"]
                    logger.info("知识增强推理完成")
                except Exception as e:
                    logger.warning(f"知识增强推理失败，使用原始排序结果: {e}")
            
            # 构建结果
            results = {
                "evaluation_id": evaluation_id,
                "model_id": model_id,
                "acquisition_function": acquisition_function,
                "optimization_direction": optimization_direction,
                "evaluation_metadata": {
                    "total_candidates": len(candidate_data_processed),
                    "selected_candidates": len(sorted_results["ranked_candidates"]),
                    "feature_dimensions": candidate_data_processed.shape[1],
                    "target_dimensions": model_info.get("target_dimension", 1),
                    "evaluation_time_seconds": (datetime.now() - start_time).total_seconds(),
                    "timestamp": datetime.now().isoformat()
                },
                "ranked_candidates": sorted_results["ranked_candidates"],
                "llm_ranked_candidates": sorted_results["llm_ranked_candidates"] if "llm_ranked_candidates" in sorted_results else None,
                "selection_strategy": sorted_results["selection_strategy"],
                "acquisition_function_parameters": {
                    "function_name": acquisition_function,
                    "beta": beta if acquisition_function == "UCB" else None,
                    "reference_point": reference_point if acquisition_function in ["qEHVI", "qNEHVI"] else None,
                    "optimization_direction": optimization_direction
                },
                "model_information": {
                    "model_type": model_info.get("model_type", "GP"),
                    "target_dimension": model_info.get("target_dimension", 1),
                    "feature_names": model_info.get("feature_names", []),
                    "training_samples": model_info.get("data_shape", {}).get("n_samples", None)
                }
            }
            
            # 保存结果
            if save_results:
                # 加载预处理管道用于反向变换
                preprocessor = self._load_preprocessing_pipeline(model_id)
                
                # 保存评估结果JSON数据
                self._save_evaluation_json(results, model_id, evaluation_id)
                
                self._save_evaluation_results(
                    results=results,
                    evaluation_id=evaluation_id,
                    model_id=model_id,
                    output_dir=output_dir,
                    candidate_data_original=candidate_data_original,
                    candidate_data_processed=candidate_data_processed,
                    predictions=predictions,
                    uncertainties=uncertainties,
                    acquisition_scores=acquisition_scores,
                    candidate_feature_names=candidate_feature_names,
                    preprocessor=preprocessor,
                    model_info=model_info
                )
                
                # 生成HTML报告
                try:
                    report_path = self.report_generator.generate_report(model_id, evaluation_id)
                    html_relative_path = get_static_url(report_path)
                    results["active_learning_report_summary_html_path"] = f"{html_relative_path}"
                    logger.info(f"HTML报告已生成: {report_path}")
                except Exception as e:
                    logger.warning(f"生成HTML报告失败: {e}")
            #精简结果
            simply_results = {
                "ranked_candidates": sorted_results["ranked_candidates"][:10],
                "llm_ranked_candidates": sorted_results["llm_ranked_candidates"][:10] if "llm_ranked_candidates" in sorted_results else None,
                "selection_strategy": sorted_results["selection_strategy"],
                "active_learning_report_summary_html_path": results["active_learning_report_summary_html_path"] if "active_learning_report_summary_html_path" in results else None,
            }
            logger.info(f"主动学习评估完成 - 模型: {model_id}, 评估ID: {evaluation_id}")
            return simply_results
            
        except Exception as e:
            logger.error(f"主动学习评估失败: {str(e)}")
            raise
    
    def _load_model_and_info(self, model_id: str) -> Tuple[Any, Dict[str, Any]]:
        """加载模型和元数据"""
        try:
            # 加载模型
            print("--------------------------------")
            print("开始加载模型")
            print("--------------------------------")
            model = self.model_manager.load_model(model_id)
            print("--------------------------------")
            print("模型加载完成")
            print("--------------------------------")
            if not isinstance(model, GPWrapper):
                raise ValueError(f"模型 {model_id} 不是高斯过程模型，无法用于主动学习")
            
            print("--------------------------------")
            print("开始获取模型信息")
            print("--------------------------------")
            # 获取模型信息
            model_info = self.model_manager.get_model_info(model_id)
            
            logger.info(f"成功加载模型: {model_id}")
            return model, model_info
            
        except Exception as e:
            logger.error(f"加载模型失败 {model_id}: {str(e)}")
            raise
    
    def _prepare_candidate_space(
        self, 
        candidate_space: Union[np.ndarray, pd.DataFrame, List[List[float]]],
        feature_names: Optional[List[str]],
        model_info: Dict[str, Any],
        model_id: str
    ) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
        """准备候选空间数据，复用预测引擎的数据准备逻辑"""
        
        # 转换为DataFrame保存原始数据
        if isinstance(candidate_space, pd.DataFrame):
            original_df = candidate_space.copy()
        elif isinstance(candidate_space, np.ndarray):
            if feature_names is None:
                feature_names = model_info.get("feature_names", [f"feature_{i}" for i in range(candidate_space.shape[1])])
            original_df = pd.DataFrame(candidate_space, columns=feature_names)
        elif isinstance(candidate_space, list):
            candidate_array = np.array(candidate_space)
            if feature_names is None:
                feature_names = model_info.get("feature_names", [f"feature_{i}" for i in range(candidate_array.shape[1])])
            original_df = pd.DataFrame(candidate_array, columns=feature_names)
        else:
            raise ValueError("不支持的候选空间数据格式")
        
        # 获取期望的特征名称
        expected_features = model_info.get("feature_names", [])
        if not expected_features:
            raise ValueError("模型元数据中缺少特征名称信息")
        
        # 验证特征
        missing_features = set(expected_features) - set(original_df.columns)
        if missing_features:
            raise ValueError(f"候选空间缺少必需的特征: {missing_features}")
        
        # 加载预处理管道
        preprocessor = self._load_preprocessing_pipeline(model_id)
        
        # 选择需要的特征并保持顺序
        df_features = original_df[expected_features]
        
        # 应用预处理
        if preprocessor:
            logger.info("对候选空间应用预处理")
            processed_data = preprocessor.transform_features(df_features)
            feature_names_used = preprocessor.feature_names_out or expected_features
        else:
            processed_data = df_features.values
            feature_names_used = expected_features
        
        return processed_data, feature_names_used, original_df
    
    def _load_preprocessing_pipeline(self, model_id: str) -> Optional[DataPreprocessor]:
        """加载预处理管道"""
        try:
            model_dir = self.models_dir / model_id
            preprocessing_pipeline_path = model_dir / "preprocessing_pipeline.pkl"
            
            if preprocessing_pipeline_path.exists():
                preprocessor = DataPreprocessor()
                preprocessor.load_pipeline(str(preprocessing_pipeline_path))
                logger.info("成功加载预处理管道")
                return preprocessor
            else:
                logger.warning("未找到预处理管道，将使用原始特征")
                return None
                
        except Exception as e:
            logger.warning(f"加载预处理管道失败: {str(e)}，将使用原始特征")
            return None
    
    def _get_predictions_and_uncertainties(
        self, 
        model: GPWrapper, 
        candidate_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """获取预测值和不确定性，复用GPWrapper的预测功能"""
        
        logger.info("计算候选点的预测值和不确定性")
        
        # 使用GPWrapper的预测功能获取预测和标准差
        predictions, uncertainties = model.predict(candidate_data, return_std=True)
        
        logger.info(f"预测形状: {predictions.shape}, 不确定性形状: {uncertainties.shape}")
        
        return predictions, uncertainties
    
    def _compute_acquisition_scores(
        self,
        model: GPWrapper,
        candidate_data: np.ndarray,
        acquisition_function: str,
        model_info: Dict[str, Any],
        optimization_direction: str = "max",
        beta: float = 0.1,
        reference_point: Optional[List[float]] = None,
        model_id: str = None
    ) -> np.ndarray:
        """计算获取函数分数"""
        
        logger.info(f"计算获取函数分数: {acquisition_function}")
        

        # 确定设备：与底层 BoTorch 模型保持一致
        model_device = next(model.model.parameters()).device if hasattr(model, 'model') and len(list(model.model.parameters())) > 0 else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 转换为Tensor并迁移到模型设备
        candidate_tensor = torch.tensor(candidate_data, **TKWARGS).to(model_device)
        
        # 获取目标维度
        target_dimension = model_info.get("target_dimension", 1)
        
        # 获取训练数据（特征和目标）
        X_baseline = None
        train_labels = None
        calculated_reference_point = None
        
        if model_id and acquisition_function in ["EI", "PI", "qEHVI", "qNEHVI", "qLogEHVI", "qLogNEHVI"]:
            try:
                X_baseline, train_labels = self._get_training_data(model_id, model_info)
                # 迁移到模型设备
                if X_baseline is not None:
                    X_baseline = X_baseline.to(model_device)
                if train_labels is not None:
                    train_labels = train_labels.to(model_device)
                logger.info(f"成功获取训练数据 - X_baseline: {X_baseline.shape}, train_predictions: {train_labels.shape}")
            except Exception as e:
                logger.warning(f"获取训练数据失败: {e}")

        
        # 获取最佳观测值（用于EI和PI）
        best_observed_value = None
        if acquisition_function in ["EI", "PI"]:
            best_observed_value = self._get_best_observed_value(model_id, optimization_direction)
        
        # 计算参考点（用于多目标获取函数）
        if acquisition_function in ["qEHVI", "qNEHVI", "qLogEHVI", "qLogNEHVI"]:
            if reference_point is not None:
                # 使用用户提供的参考点
                calculated_reference_point = reference_point
                logger.info(f"使用用户提供的参考点: {calculated_reference_point}")
            elif train_labels is not None:
                # 使用find_reference_point函数计算参考点
                calculated_reference_point = find_reference_point(train_labels, optimization_direction)
                logger.info(f"使用find_reference_point计算参考点: {calculated_reference_point}")
            else:
                logger.warning("无法获取训练数据来计算参考点，使用默认值")
                calculated_reference_point = torch.zeros(target_dimension, **TKWARGS).to(model_device).tolist()
        
        # 创建获取函数
        acq_function = self._create_acquisition_function(
            model=model.model,  # 使用内部的BoTorch模型
            acquisition_function=acquisition_function,
            target_dimension=target_dimension,
            best_observed_value=best_observed_value,
            train_labels=train_labels,
            X_baseline=X_baseline,
            reference_point=calculated_reference_point,
            beta=beta,
            optimization_direction=optimization_direction
        )
        
        # 计算获取函数值
        acquisition_scores = []
        for i in range(len(candidate_data)):
            candidate_point = candidate_tensor[i:i+1]  # 保持批次维度
            score = acq_function(candidate_point).detach().cpu().numpy()
            acquisition_scores.append(score)
        
        acquisition_scores = np.array(acquisition_scores).squeeze()
        
        logger.info(f"获取函数分数范围: [{acquisition_scores.min():.6f}, {acquisition_scores.max():.6f}]")
        
        return acquisition_scores
    
    def _create_acquisition_function(
        self,
        model: torch.nn.Module,
        acquisition_function: str,
        target_dimension: int,
        best_observed_value: Optional[torch.Tensor] = None,
        train_labels: Optional[torch.Tensor] = None,
        X_baseline: Optional[torch.Tensor] = None,
        reference_point: Optional[List[float]] = None,
        beta: float = 0.1,
        optimization_direction: str = "max"
    ):
        """创建获取函数（优化方向已在best_observed_value和reference_point中处理）"""
        
        logger.info(f"创建获取函数: {acquisition_function}")
        # 统一设备：与模型相同
        model_device = next(model.parameters()).device if len(list(model.parameters())) > 0 else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 所有获取函数都按最大化方式工作，因为优化方向已经在前面处理了
        if acquisition_function == "EI":
            if best_observed_value is None:
                raise ValueError("EI获取函数需要best_observed_value")
            if optimization_direction == "min":
                return ExpectedImprovement(model=model, best_f=best_observed_value.to(model_device), maximize=False)
            else:
                return ExpectedImprovement(model=model, best_f=best_observed_value.to(model_device), maximize=True)
        
        elif acquisition_function == "UCB":
            if optimization_direction == "min":
                return UpperConfidenceBound(model=model, beta=beta, maximize=False)
            else:
                return UpperConfidenceBound(model=model, beta=beta, maximize=True)
        
        elif acquisition_function == "PI":
            if best_observed_value is None:
                raise ValueError("PI获取函数需要best_observed_value")
            
            if optimization_direction == "min":
                return ProbabilityOfImprovement(model=model, best_f=best_observed_value.to(model_device), maximize=False)
            else:
                return ProbabilityOfImprovement(model=model, best_f=best_observed_value.to(model_device), maximize=True)
        
        elif acquisition_function == "qEHVI":
            if train_labels is None or reference_point is None:
                raise ValueError("qEHVI获取函数需要train_labels和reference_point")
            
            ref_point_tensor = torch.tensor(reference_point, **TKWARGS).to(model_device)
            # 多目标优化只支持最大化，不需要调整训练标签
            partitioning = FastNondominatedPartitioning(ref_point=ref_point_tensor, Y=train_labels)
            return qExpectedHypervolumeImprovement(
                model=model,
                ref_point=ref_point_tensor,
                partitioning=partitioning,
            )
        elif acquisition_function == "qLogEHVI":
            if train_labels is None or reference_point is None:
                raise ValueError("qLogEHVI获取函数需要train_labels和reference_point")
            
            ref_point_tensor = torch.tensor(reference_point, **TKWARGS).to(model_device)
            partitioning = FastNondominatedPartitioning(ref_point=ref_point_tensor, Y=train_labels)

            return qLogExpectedHypervolumeImprovement(
                  model=model,
                ref_point=ref_point_tensor,
                partitioning=partitioning,
            )
        elif acquisition_function == "qNEHVI":
            if reference_point is None:
                raise ValueError("qNEHVI获取函数需要reference_point")
            
            ref_point_tensor = torch.tensor(reference_point, **TKWARGS).to(model_device)
            baseline_X = X_baseline
            qnehvi_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([50]))
            
            return qNoisyExpectedHypervolumeImprovement(
                model=model,
                ref_point=ref_point_tensor,
                X_baseline=baseline_X,
                prune_baseline=True,
                sampler=qnehvi_sampler
            )
        elif acquisition_function == "qLogNEHVI":
            if reference_point is None:
                raise ValueError("qLogNEHVI获取函数需要reference_point")
            
            ref_point_tensor = torch.tensor(reference_point, **TKWARGS).to(model_device)
            baseline_X = X_baseline
            qnehvi_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([50]))

            return qLogNoisyExpectedHypervolumeImprovement(
                model=model,
                ref_point=ref_point_tensor,
                X_baseline=baseline_X,
                prune_baseline=True,
                sampler=qnehvi_sampler
            )
        else:
            raise ValueError(f"不支持的获取函数: {acquisition_function}")
    
    def _get_best_observed_value(self, model_id: str, optimization_direction: str = "max") -> torch.Tensor:
        """获取最佳观测值，根据优化方向调整"""
        original_data_path = self.models_dir / model_id / "processed_data" / "processed_data.csv"
        original_data = pd.read_csv(original_data_path)
        original_data = original_data[original_data.columns[-1]].values
        
        if optimization_direction == "max":
            best_value = original_data.max()
            logger.info(f"最大化：从原始数据中获取最佳观测值: {best_value.item()}")
        else:  # direction == "min"
            # 对于最小化，获取最小值并取负数
            min_value = original_data.min()
            best_value = min_value  # 取负数，使获取函数能够按最大化处理
            logger.info(f"最小化：从原始数据中获取最小值 {min_value.item()}")
        
        return torch.tensor(best_value, **TKWARGS)

    
    def _get_training_data(self, model_id: str, model_info: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """从原始数据获取训练特征和目标值"""
        
        # 从原始数据文件读取训练数据
        original_data_path = self.models_dir / model_id / "processed_data" / "processed_data.csv"

        # 读取原始数据
        original_data = pd.read_csv(original_data_path)
        target_dimension = model_info.get("target_dimension", 1)
        
        # 分离特征和目标
        # 目标在最后target_dimension列
        feature_data = original_data.iloc[:, :-target_dimension].values
        target_data = original_data.iloc[:, -target_dimension:].values
        
        # 转换为张量
        X_baseline = torch.tensor(feature_data, **TKWARGS)
        train_targets = torch.tensor(target_data, **TKWARGS)
        
        logger.info(f"从原始数据获取训练数据 - 特征形状: {X_baseline.shape}, 目标形状: {train_targets.shape}")
        
        return X_baseline, train_targets
    
    def _get_training_predictions(self, model: GPWrapper, model_info: Dict[str, Any]) -> torch.Tensor:
        """获取训练数据的预测值"""
        
        if hasattr(model.model, 'train_targets') and model.model.train_targets is not None:
            train_targets = model.model.train_targets
            logger.info(f"从模型获取训练预测，形状: {train_targets.shape}")
            return train_targets
        
        # 备用方案：从原始数据获取
        model_id = getattr(self, '_current_model_id', None)
        if model_id:
            try:
                _, train_targets = self._get_training_data(model_id, model_info)
                logger.info(f"从原始数据获取训练预测，形状: {train_targets.shape}")
                return train_targets
            except Exception as e:
                logger.warning(f"从原始数据获取训练预测失败: {e}")
        
        # 最后的备用方案：返回默认值
        target_dimension = model_info.get("target_dimension", 1)
        default_predictions = torch.zeros(1, target_dimension, **TKWARGS)
        logger.warning(f"无法获取训练预测，使用默认形状: {default_predictions.shape}")
        return default_predictions
    
    def _rank_candidates(
        self,
        candidate_data_processed: pd.DataFrame,
        predictions: np.ndarray,
        uncertainties: np.ndarray,
        acquisition_scores: np.ndarray,
        candidate_feature_names: List[str],
        model_info: Dict[str, Any],
        candidate_data_original: pd.DataFrame,
        preprocessor: Optional[DataPreprocessor] = None,
        top_k: Optional[int] = None,
        random_selection_ratio: Optional[float] = 0.3,
        random_selection_count: Optional[int] = None,
        enable_random_selection: Optional[bool] = None
    ) -> Dict[str, Any]:
        """排序候选点"""
        
        # 按获取函数分数排序（从高到低）
        sorted_indices = np.argsort(-acquisition_scores)
        
        # 确定是否启用随机选择
        total_candidates = len(sorted_indices)
        if enable_random_selection is None:
            # 当候选空间大于100时自动启用随机选择
            use_random_selection = total_candidates > 100
        else:
            use_random_selection = enable_random_selection
        
        # 初始化变量
        top_ratio_count = 0
        
        # 选择候选点
        if use_random_selection and random_selection_ratio is not None:
            # 使用随机选择策略
            # 计算前30%（或指定比例）的候选点数量
            top_ratio_count = max(1, int(total_candidates * random_selection_ratio))
            top_candidates_indices = sorted_indices[:top_ratio_count]
            
            # 确定要随机选择的数量
            if random_selection_count is not None:
                num_to_select = min(random_selection_count, len(top_candidates_indices))
            elif top_k is not None:
                num_to_select = min(top_k, len(top_candidates_indices))
            else:
                num_to_select = len(top_candidates_indices)
            
            # 从前30%中随机选择
            np.random.seed(42)  # 设置随机种子确保可重现性
            selected_indices = np.random.choice(
                top_candidates_indices, 
                size=num_to_select, 
                replace=False
            )
            
            # 按原始排序重新排列选中的候选点
            selected_indices = selected_indices[np.argsort(-acquisition_scores[selected_indices])]
            
            logger.info(f"随机选择模式: 从前{int(random_selection_ratio*100)}%的候选点({top_ratio_count}个)中随机选择{num_to_select}个")
            
        else:
            # 使用传统的top-k选择
            if top_k is not None:
                selected_indices = sorted_indices[:top_k]
            else:
                selected_indices = sorted_indices
            
            logger.info(f"Top-K选择模式: 选择前{len(selected_indices)}个候选点")
        
        # 构建排序结果
        ranked_candidates = []
        
        for rank, idx in enumerate(selected_indices):
            # 获取原始特征值（使用候选数据DataFrame的相应行）
            original_features = candidate_data_original.iloc[idx]
            
            # 获取预处理后的预测值
            processed_predictions = np.atleast_1d(predictions[idx])
            
            # 尝试还原预测值到原始尺度
            original_predictions = None
            if preprocessor is not None and hasattr(preprocessor, 'inverse_transform_target') and preprocessor.target_is_fitted:
                try:
                    pred_reshaped = processed_predictions.reshape(1, -1) if processed_predictions.ndim == 1 and len(processed_predictions) > 1 else processed_predictions.reshape(1, 1)
                    original_predictions = preprocessor.inverse_transform_target(pred_reshaped).flatten()
                    logger.debug(f"候选点 {idx} 预测值反向变换成功")
                except Exception as e:
                    logger.debug(f"候选点 {idx} 预测值反向变换失败: {e}，使用处理后的值")
                    original_predictions = processed_predictions
            else:
                original_predictions = processed_predictions
                
            candidate_info = {
                "rank": rank + 1,
                "candidate_index": int(idx),
                "acquisition_score": float(acquisition_scores[idx]),
                "features": {
                    str(name): float(value) 
                    for name, value in original_features.items()
                },
                "predictions": {
                    "processed": {
                        f"target_{i}": float(pred) 
                        for i, pred in enumerate(processed_predictions)
                    },
                    "original": {
                        f"target_{i}": float(pred) 
                        for i, pred in enumerate(np.atleast_1d(original_predictions))
                    }
                },
                "uncertainties": {
                    f"target_{i}_std": float(std) 
                    for i, std in enumerate(np.atleast_1d(uncertainties[idx]))
                }
            }
            
            ranked_candidates.append(candidate_info)
        
        logger.info(f"排序完成，返回前 {len(ranked_candidates)} 个候选点")
        
        # 构建选择策略信息
        selection_strategy = {
            "method": "random_selection" if use_random_selection and random_selection_ratio is not None else "top_k",
            "total_candidates": total_candidates,
            "selected_count": len(ranked_candidates)
        }
        
        if use_random_selection and random_selection_ratio is not None:
            selection_strategy.update({
                "top_ratio": random_selection_ratio,
                "top_ratio_count": top_ratio_count,
                "random_seed": 42
            })
        
        return {
            "ranked_candidates": ranked_candidates,
            "selection_strategy": selection_strategy
        }
    
    def _save_evaluation_results(
        self,
        results: Dict[str, Any],
        evaluation_id: str,
        model_id: str,
        output_dir: Optional[str] = None,
        candidate_data_original: Optional[pd.DataFrame] = None,
        candidate_data_processed: Optional[np.ndarray] = None,
        predictions: Optional[np.ndarray] = None,
        uncertainties: Optional[np.ndarray] = None,
        acquisition_scores: Optional[np.ndarray] = None,
        candidate_feature_names: Optional[List[str]] = None,
        preprocessor: Optional[DataPreprocessor] = None,
        model_info: Optional[Dict[str, Any]] = None
    ) -> None:
        """保存评估结果"""
        
        if output_dir:
            save_dir = Path(output_dir)
        else:
            save_dir = self.models_dir / model_id / "active_learning" / evaluation_id
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存JSON结果
        json_path = save_dir / f"active_learning.json"
        # with open(json_path, 'w', encoding='utf-8') as f:
        #     json.dump(results, f, indent=2, ensure_ascii=False)
        
        # 功能1: 保存所有候选空间的完整结果表格（处理后的数据）
        if (candidate_data_processed is not None and predictions is not None and 
            uncertainties is not None and acquisition_scores is not None):
            self._save_complete_results_table(
                save_dir, evaluation_id, candidate_data_processed, predictions,
                uncertainties, acquisition_scores, candidate_feature_names
            )
        
        # 功能2: 保存还原后的完整结果表格（原始尺度）
        if (candidate_data_original is not None and predictions is not None and 
            uncertainties is not None and acquisition_scores is not None and 
            preprocessor is not None):
            print("开始保存还原后的完整结果表格（原始尺度）")
            self._save_restored_results_table(
                save_dir, evaluation_id, candidate_data_original, candidate_data_processed,
                predictions, uncertainties, acquisition_scores, preprocessor, model_info
            )
        
        # 保存CSV格式的候选点排序
        if results["ranked_candidates"]:
            csv_data = []
            for candidate in results["ranked_candidates"]:
                row = {
                    "rank": candidate["rank"],
                    "candidate_index": candidate["candidate_index"],
                    "acquisition_score": candidate["acquisition_score"]
                }
                # 添加特征
                row.update({f"feature_{k}": v for k, v in candidate["features"].items()})
                # 添加预测值
                row.update({f"prediction_{k}": v for k, v in candidate["predictions"].items()})
                # 添加不确定性
                row.update({f"uncertainty_{k}": v for k, v in candidate["uncertainties"].items()})
                
                csv_data.append(row)
            
            df = pd.DataFrame(csv_data)
            csv_path = save_dir / f"ranked_candidates.csv"
            df.to_csv(csv_path, index=False)
            
            logger.info(f"评估结果已保存到: {json_path}")
            logger.info(f"排序候选点已保存到: {csv_path}")

    def _save_evaluation_json(self, results: Dict[str, Any], model_id: str, evaluation_id: str) -> None:
        """保存评估结果的JSON数据"""
        try:
            save_dir = self.models_dir / model_id / "active_learning" / evaluation_id
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # 生成带时间戳的文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            json_filename = f"evaluation.json"
            json_path = save_dir / json_filename
            
            # 如果启用了知识增强推理，添加相关结果到数据中
            if results.get("llm_ranked_candidates"):
                llm_candidates = [c for c in results["llm_ranked_candidates"] if "llm_rank" in c]
                results["llm_reasoning_results"] = {
                    "selected_count": len(llm_candidates),
                    "llm_reasoning": results.get("llm_reasoning", ""),
                    "prompt_used": results.get("prompt_used", "")
                }
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"评估结果JSON数据已保存到: {json_path}")
            
        except Exception as e:
            logger.error(f"保存评估结果JSON数据失败: {str(e)}")

    def _save_complete_results_table(
        self,
        save_dir: Path,
        evaluation_id: str,
        candidate_data_processed: np.ndarray,
        predictions: np.ndarray,
        uncertainties: np.ndarray,
        acquisition_scores: np.ndarray,
        candidate_feature_names: List[str]
    ) -> None:
        """保存所有候选空间的完整结果表格（处理后的数据）"""
        
        try:
            # 创建完整的结果数据
            complete_data = []
            
            for i in range(len(candidate_data_processed)):
                row = {
                    "candidate_index": i,
                    "acquisition_score": float(acquisition_scores[i])
                }
                
                # 添加处理后的特征
                for j, feature_name in enumerate(candidate_feature_names):
                    row[f"processed_feature_{feature_name}"] = float(candidate_data_processed[i, j])
                
                # 添加预测值（处理后的尺度）
                pred_values = np.atleast_1d(predictions[i])
                for j, pred in enumerate(pred_values):
                    row[f"processed_prediction_target_{j}"] = float(pred)
                
                # 添加不确定性
                uncert_values = np.atleast_1d(uncertainties[i])
                for j, uncert in enumerate(uncert_values):
                    row[f"uncertainty_target_{j}_std"] = float(uncert)
                
                complete_data.append(row)
            
            # 保存为CSV
            df_complete = pd.DataFrame(complete_data)
            
            # 按获取函数分数排序
            df_complete = df_complete.sort_values("acquisition_score", ascending=False)
            
            complete_csv_path = save_dir / f"complete_results_processed.csv"
            df_complete.to_csv(complete_csv_path, index=False)
            
            logger.info(f"完整结果表格（处理后数据）已保存到: {complete_csv_path}")
            
        except Exception as e:
            logger.error(f"保存完整结果表格失败: {str(e)}")

    def _save_restored_results_table(
        self,
        save_dir: Path,
        evaluation_id: str,
        candidate_data_original: pd.DataFrame,
        candidate_data_processed: np.ndarray,
        predictions: np.ndarray,
        uncertainties: np.ndarray,
        acquisition_scores: np.ndarray,
        preprocessor: DataPreprocessor,
        model_info: Dict[str, Any]
    ) -> None:
        """保存还原后的完整结果表格（原始尺度）"""
        
        try:
            # 创建还原后的结果数据
            restored_data = []
            
            for i in range(len(candidate_data_original)):
                row = {
                    "candidate_index": i,
                    "acquisition_score": float(acquisition_scores[i])
                }
                
                # 添加原始特征（直接从原始数据获取）
                original_features = candidate_data_original.iloc[i]
                for feature_name, value in original_features.items():
                    row[f"original_feature_{feature_name}"] = float(value)
                
                # 还原预测值到原始尺度
                try:
                    pred_values = np.atleast_1d(predictions[i])

                    if hasattr(preprocessor, 'inverse_transform_target') and preprocessor.target_is_fitted:

                        # 如果预测值是多维的，需要reshape
                        if pred_values.ndim == 1 and len(pred_values) > 1:
                            pred_reshaped = pred_values.reshape(1, -1)
                        else:
                            pred_reshaped = pred_values.reshape(1, 1)
                        
                        restored_predictions = preprocessor.inverse_transform_target(pred_reshaped).flatten()
                        logger.debug(f"预测值反向变换成功: {pred_values} -> {restored_predictions}")
                    else:
          
                        restored_predictions = pred_values
                        logger.debug("未应用预测值反向变换，使用原始预测值")
                    
                    for j, pred in enumerate(np.atleast_1d(restored_predictions)):
                        row[f"original_prediction_target_{j}"] = float(pred)
                        
                except Exception as e:
                    logger.warning(f"候选点 {i} 预测值反向变换失败: {e}，使用处理后的值")
                    pred_values = np.atleast_1d(predictions[i])
                    for j, pred in enumerate(pred_values):
                        row[f"original_prediction_target_{j}"] = float(pred)
                
                # 还原不确定性到原始尺度（需要乘以缩放因子）
                uncert_values = np.atleast_1d(uncertainties[i])
                for j, uncert in enumerate(uncert_values):
                    try:
                        # 获取目标值的缩放因子
                        if hasattr(preprocessor, 'target_scaler') and preprocessor.target_scaler is not None:
                            # 对于StandardScaler，缩放因子是标准差
                            if hasattr(preprocessor.target_scaler, 'scale_'):
                                scale_array = np.atleast_1d(preprocessor.target_scaler.scale_)
                                if len(scale_array) > j:
                                    scale_factor = scale_array[j]
                                else:
                                    scale_factor = scale_array[0] if len(scale_array) > 0 else 1.0
                                    
                                # 不确定性需要乘以缩放因子来还原到原始尺度
                                original_uncertainty = float(uncert) * float(scale_factor)
                                logger.debug(f"不确定性缩放: {uncert} * {scale_factor} = {original_uncertainty}")
                            else:
                                original_uncertainty = float(uncert)
                                logger.debug("缩放器没有scale_属性，使用原始不确定性")
                        else:
                            original_uncertainty = float(uncert)
                            logger.debug("没有目标缩放器，使用原始不确定性")
                            
                        row[f"original_uncertainty_target_{j}_std"] = original_uncertainty
                        
                    except Exception as e:
                        logger.warning(f"候选点 {i} 目标 {j} 不确定性缩放失败: {e}，使用处理后的值")
                        row[f"original_uncertainty_target_{j}_std"] = float(uncert)
                
                restored_data.append(row)
            
            # 保存为CSV
            df_restored = pd.DataFrame(restored_data)
            
            # 按获取函数分数排序
            df_restored = df_restored.sort_values("acquisition_score", ascending=False)
            
            restored_csv_path = save_dir / f"complete_results_original.csv"
            df_restored.to_csv(restored_csv_path, index=False)
            
            logger.info(f"完整结果表格（原始尺度）已保存到: {restored_csv_path}")
            
        except Exception as e:
            logger.error(f"保存还原结果表格失败: {str(e)}")


def find_reference_point(observed_values: torch.Tensor, optimization_direction: str = "max") -> torch.Tensor:
    """
    寻找多目标优化的参考点，多目标优化只支持最大化
    
    Args:
        observed_values: 观测值张量 (n_points, n_objectives)
        optimization_direction: 优化方向，多目标优化只支持"max"
        
    Returns:
        参考点张量
    """
    # 多目标优化只支持最大化，不需要调整观测值
    if optimization_direction != "max":
        raise ValueError("多目标优化只支持最大化 (optimization_direction='max')")
    
    # 直接使用原始观测值计算参考点
    pareto_mask = is_non_dominated(observed_values)
    pareto_points = observed_values[pareto_mask]

    reference_point = infer_reference_point(pareto_points)
    
    logger.info(f"优化方向: {optimization_direction}")
    logger.info(f"参考点: {reference_point}")
    
    return reference_point 