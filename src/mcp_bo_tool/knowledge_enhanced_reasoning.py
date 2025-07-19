"""
知识增强推理模块

该模块提供基于大语言模型的知识增强推理功能，用于从领域知识角度
重新评估和排序候选材料，提升贝叶斯优化的效果。

功能特性:
- 训练数据和候选数据的Markdown表格转换
- 基于领域背景的智能Prompt构建
- 大语言模型调用和回复解析
- 候选材料的知识驱动重排序
"""

import logging
import json
import re
import os
from typing import Dict, Any, List, Optional
import pandas as pd
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
logger = logging.getLogger(__name__)


class KnowledgeEnhancedReasoning:
    """
    知识增强推理引擎
    
    使用大语言模型基于领域知识对候选材料进行重新评估和排序
    """
    
    def __init__(self, models_dir: str = "trained_models"):
        """
        初始化知识增强推理引擎
        
        Args:
            models_dir: 模型存储目录
        """
        self.models_dir = Path(models_dir)
        logger.info("初始化知识增强推理引擎")
    
    def perform_reasoning(
        self,
        model_id: str,
        model_info: Dict[str, Any],
        sorted_results: Dict[str, Any],
        background_description: str,
        candidate_feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        执行知识增强推理，使用大语言模型基于领域知识选择最有价值的候选材料
        
        Args:
            model_id: 模型ID
            model_info: 模型信息
            sorted_results: 排序后的候选结果
            background_description: 背景描述
            candidate_feature_names: 候选特征名称列表
            
        Returns:
            增强后的推理结果
        """
        logger.info("构建知识增强推理的数据输入...")
        
        # 获取训练数据
        training_data,feature_promot = self._get_training_data_for_llm(model_id, model_info, candidate_feature_names)
        
        # 获取候选数据
        candidate_data = sorted_results["ranked_candidates"]
        
        # 转换为Markdown表格
        training_md_table = self._convert_to_markdown_table(training_data, "know data", candidate_feature_names, model_info)
        candidate_md_table = self._convert_candidates_to_markdown_table(candidate_data, "candidate data", candidate_feature_names)
        
        # 构建prompt
        prompt = self._build_llm_prompt(background_description, training_md_table, candidate_md_table, len(candidate_data))
        
        # 调用大语言模型
        llm_response = self._call_llm(prompt)
        
        # 解析LLM回复并重新排序候选点
        enhanced_candidates = self._parse_llm_response(llm_response, candidate_data)
        
        return {
            "llm_recommended_candidates": enhanced_candidates,
            "selection_strategy": "knowledge_enhanced_reasoning",
            "llm_reasoning": llm_response,
            "prompt_used": prompt
        }
    
    def _get_training_data_for_llm(self, model_id: str, model_info: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
        """获取训练数据用于LLM分析"""
        try:
            # 从原始数据文件读取训练数据
            original_data_path = self.models_dir / model_id / "raw_data.csv"
            training_data = pd.read_csv(original_data_path)
            
            # 设置列名
            target_dimension = model_info.get("target_dimension", 1)
            n_features = len(training_data.columns) - target_dimension
            
            # 特征列名
            if len(feature_names) == n_features:
                feature_columns = feature_names
            else:
                feature_columns = [f"特征_{i+1}" for i in range(n_features)]
            

            target_columns = training_data.columns[-target_dimension:].tolist()
            feature_promot = f""" the feature of the training data is:
            {feature_columns}
            the target of the training data is:
            {target_columns}
            """
            # 重命名列
            
            return training_data,feature_promot
            
        except Exception as e:
            logger.error(f"获取训练数据失败: {e}")
            return pd.DataFrame()
    
    def _convert_to_markdown_table(self, data: pd.DataFrame, table_title: str, feature_names: List[str], model_info: Dict[str, Any]) -> str:
        """将数据转换为Markdown表格格式"""
        if data.empty:
            return f"## {table_title}\n\\no data\n\n"
        
        # 限制显示行数（避免token过多）
        max_rows = 50
        if len(data) > max_rows:
            data_sample = data.head(max_rows)
            truncated_note = f"\n\n*Note: To save space, only the first {max_rows} rows of data are displayed, and the actual training data has {len(data)} rows*\n"
        else:
            data_sample = data
            truncated_note = ""
        
        # 构建Markdown表格
        md_table = f"## {table_title}\n\n"
        md_table += "| " + " | ".join([f"**{col}**" for col in data_sample.columns]) + " |\n"
        md_table += "| " + " | ".join(["---"] * len(data_sample.columns)) + " |\n"
        
        for _, row in data_sample.iterrows():
            formatted_row = []
            for value in row:
                if isinstance(value, (int, float)):
                    formatted_row.append(f"{value:.4f}")
                else:
                    formatted_row.append(str(value))
            md_table += "| " + " | ".join(formatted_row) + " |\n"
        
        md_table += truncated_note + "\n"
        
        return md_table
    
    def _convert_candidates_to_markdown_table(self, candidates: List[Dict], table_title: str, feature_names: List[str]) -> str:
        """将候选数据转换为Markdown表格格式"""
        if not candidates:
            return f"## {table_title}\n\\no candidate data\n\n"
        
        # 获取所有可能的列名
        all_keys = set()
        for candidate in candidates:
            all_keys.update(candidate.keys())
        
        # 排序列名，确保重要信息在前面
        priority_keys = ["candidate_id", "rank"]
        feature_keys = [key for key in all_keys if any(fn in key for fn in feature_names) or "original_" in key]
        prediction_keys = [key for key in all_keys if "prediction" in key or "uncertainty" in key]
        acquisition_keys = [key for key in all_keys if "acquisition" in key]
        other_keys = [key for key in all_keys if key not in priority_keys + feature_keys + prediction_keys + acquisition_keys]
        
        ordered_keys = priority_keys + feature_keys + prediction_keys + acquisition_keys + other_keys
        ordered_keys = [key for key in ordered_keys if key in all_keys]
        
        # 构建Markdown表格
        md_table = f"## {table_title}\n\n"
        md_table += "| " + " | ".join([f"**{key}**" for key in ordered_keys]) + " |\n"
        md_table += "| " + " | ".join(["---"] * len(ordered_keys)) + " |\n"
        
        for candidate in candidates:
            formatted_row = []
            for key in ordered_keys:
                value = candidate.get(key, "N/A")
                if isinstance(value, (int, float)) and value != "N/A":
                    formatted_row.append(f"{value:.4f}")
                else:
                    formatted_row.append(str(value))
            md_table += "| " + " | ".join(formatted_row) + " |\n"
        
        md_table += "\n"
        
        return md_table
    
    def _build_llm_prompt(self, background_description: str, training_table: str, candidate_table: str, num_candidates: int) -> str:
        """构建发送给LLM的prompt"""
        prompt = f"""you are a material science expert, helping to conduct material discovery and optimization. Please use your domain knowledge to select the most valuable candidate materials based on the provided training data and candidate materials.

## background description:
{background_description}
## current know data:
{training_table}
## candidate data:
{candidate_table}

## task requirements:
Please select the most valuable materials from the candidate materials based on the following aspects:

1. **domain knowledge matching**: Evaluate which candidate materials are most likely to have excellent performance based on the basic principles of material science.
2. **training data pattern**: Analyze the patterns in the training data to identify the characteristics of high-performance materials.

## output format:
Please return your recommended results in the following JSON format (only return JSON, no additional explanation):

```json
{{
    "recommended_candidates": [
        {{
            "candidate_id": "candidate material ID",
            "rank": 1,
            "reasoning": "the specific reason for selecting this material"
        }},
        {{
            "candidate_id": "candidate material ID", 
            "rank": 2,
            "reasoning": "the specific reason for selecting this material"
        }}
    ],
    "overall_reasoning": "the overall analysis and recommendation strategy"
}}
```

you need to select 5 most valuable materials from the candidate materials, and give your recommendation reasoning."""

        return prompt
    
    def _call_llm(self, prompt: str) -> str:
        """调用大语言模型"""
        try:
            # 获取API密钥
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("未找到OPENAI_API_KEY环境变量")
            
            # 初始化OpenAI客户端
            client = OpenAI(api_key=api_key)
            
            # 调用GPT模型
            response = client.chat.completions.create(
                model="gpt-4o",  # 使用GPT-4模型获得更好的推理能力
                messages=[
                    {
                        "role": "system", 
                        "content": "you are a material science expert, helping to conduct material discovery and optimization. Please strictly follow the required JSON format and do not include any other content."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.3,  # 降低温度以获得更一致的结果
                max_tokens=4000
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"调用大语言模型失败: {e}")
            raise
    
    def _parse_llm_response(self, llm_response: str, original_candidates: List[Dict]) -> List[Dict]:
        """解析LLM回复并重新排序候选点"""
        try:
            # 提取JSON部分
            json_match = re.search(r'```json\s*(.*?)\s*```', llm_response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # 如果没有代码块标记，尝试直接解析
                json_str = llm_response.strip()
            
            # 解析JSON
            llm_result = json.loads(json_str)
            recommended_candidates = llm_result.get("recommended_candidates", [])
            
            # 创建ID到候选材料的映射
            candidate_map = {str(candidate.get("candidate_id", i)): candidate for i, candidate in enumerate(original_candidates)}
            
            # 根据LLM推荐重新排序
            reordered_candidates = []
            used_ids = set()
            
            # 按LLM推荐的顺序添加
            for rec in recommended_candidates:
                candidate_id = str(rec.get("candidate_id"))
                if candidate_id in candidate_map and candidate_id not in used_ids:
                    candidate = candidate_map[candidate_id].copy()
                    candidate["llm_rank"] = rec.get("rank", len(reordered_candidates) + 1)
                    candidate["llm_reasoning"] = rec.get("reasoning", "")
                    reordered_candidates.append(candidate)
                    used_ids.add(candidate_id)
            
            # 添加未被LLM明确推荐的候选材料（保持原顺序）
            for i, candidate in enumerate(original_candidates):
                candidate_id = str(candidate.get("candidate_id", i))
                if candidate_id not in used_ids:
                    candidate_copy = candidate.copy()
                    candidate_copy["llm_rank"] = len(reordered_candidates) + 1
                    candidate_copy["llm_reasoning"] = "未在LLM推荐中明确提及"
                    reordered_candidates.append(candidate_copy)
            
            logger.info(f"LLM重新排序完成，共{len(reordered_candidates)}个候选材料")
            return reordered_candidates
            
        except Exception as e:
            logger.error(f"解析LLM回复失败: {e}")
            logger.error(f"LLM回复内容: {llm_response}")
            # 如果解析失败，返回原始候选材料并添加错误信息
            for candidate in original_candidates:
                candidate["llm_rank"] = candidate.get("rank", 0)
                candidate["llm_reasoning"] = f"LLM回复解析失败: {str(e)}"
            return original_candidates
    
    @staticmethod
    def validate_parameters(knowledge_enhanced_reasoning: bool, background_description: Optional[str]) -> None:
        """
        验证知识增强推理相关参数
        
        Args:
            knowledge_enhanced_reasoning: 是否启用知识增强推理
            background_description: 背景描述
            
        Raises:
            ValueError: 参数验证失败时抛出
        """
        if knowledge_enhanced_reasoning and not background_description:
            raise ValueError("启用知识增强推理时必须提供background_description参数") 