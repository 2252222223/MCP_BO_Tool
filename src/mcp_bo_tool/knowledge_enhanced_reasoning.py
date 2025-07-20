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
        current_evaluation_id: str,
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
            current_evaluation_id: 当前评估ID
            sorted_results: 排序后的候选结果
            background_description: 背景描述
            candidate_feature_names: 候选特征名称列表
            
        Returns:
            增强后的推理结果
        """
        logger.info("构建知识增强推理的数据输入...")
        
        # 获取训练数据
        training_data, feature_promot = self._get_training_data_for_llm(model_id, model_info, candidate_feature_names)
        
        # 获取候选数据
        candidate_data = sorted_results["ranked_candidates"]
        
        # 转换为Markdown表格
        training_md_table = self._convert_to_markdown_table(training_data, "know data", candidate_feature_names, model_info)
        candidate_md_table = self._convert_candidates_to_markdown_table(candidate_data, "candidate data", candidate_feature_names)
        
        # 构建prompt（添加特征描述）
        prompt = self._build_llm_prompt(background_description, training_md_table, candidate_md_table, len(candidate_data), feature_promot)

        # 调用大语言模型
        llm_response = self._call_llm(prompt)
        # 解析LLM回复并重新排序候选点
        enhanced_candidates = self._parse_llm_response(llm_response, candidate_data)

        
        # 保存结果为CSV文件
        _,llm_selected_candidates = self._save_results_to_csv(enhanced_candidates, model_id, current_evaluation_id, candidate_feature_names, llm_response)
        
        return {
            "llm_recommended_candidates": llm_selected_candidates,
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
        """将候选数据转换为Markdown表格格式，只显示样品序号和原始特征"""
        if not candidates:
            return f"## {table_title}\n\nno candidate data\n\n"
        
        # 只保留样品序号和原始特征相关的列
        priority_keys = ["candidate_index", "rank"]  # 样品序号相关
        
        # 查找原始特征列（以"original_"开头或在feature_names中的列）
        all_keys = set()
        for candidate in candidates:
            all_keys.update(candidate.keys())
        
        # 获取原始特征列
        feature_keys = []
        for key in all_keys:
            # 检查是否是原始特征（从features字典中提取）
            if key == "features":
                # 如果有features字典，我们需要特殊处理
                continue
            # 或者查找以original_开头的特征列
            if key.startswith("original_") and any(fn in key for fn in feature_names):
                feature_keys.append(key)
        
        # 如果没有找到原始特征列，尝试从features字典中获取
        if not feature_keys:
            # 检查是否有features字典
            sample_candidate = candidates[0] if candidates else {}
            if "features" in sample_candidate and isinstance(sample_candidate["features"], dict):
                # 使用features字典中的键作为特征列
                feature_keys = list(sample_candidate["features"].keys())
                use_features_dict = True
            else:
                # 回退到查找包含特征名的列
                feature_keys = [key for key in all_keys if any(fn in key for fn in feature_names)]
                use_features_dict = False
        else:
            use_features_dict = False
        
        # 构建最终的列顺序
        ordered_keys = []
        
        # 添加序号相关列
        for key in priority_keys:
            if key in all_keys:
                ordered_keys.append(key)
        
        # 添加特征列
        if use_features_dict:
            ordered_keys.extend(feature_keys)
        else:
            ordered_keys.extend([key for key in feature_keys if key in all_keys])
        
        # 构建Markdown表格
        md_table = f"## {table_title}\n\n"
        
        # 表头
        if use_features_dict:
            header_names = ["sample_index"] + feature_keys
        else:
            header_names = []
            for key in ordered_keys:
                if key == "candidate_index":
                    header_names.append("sample_index")
                elif key == "rank":
                    header_names.append("rank")
                else:
                    header_names.append(key)
        
        md_table += "| " + " | ".join([f"**{name}**" for name in header_names]) + " |\n"
        md_table += "| " + " | ".join(["---"] * len(header_names)) + " |\n"
        
        # 数据行
        for candidate in candidates:
            formatted_row = []
            
            if use_features_dict:
                # 添加样品序号
                candidate_index = candidate.get("candidate_index", candidate.get("rank", "N/A"))
                formatted_row.append(str(candidate_index))
                
                # 添加特征值
                features_dict = candidate.get("features", {})
                for feature_key in feature_keys:
                    value = features_dict.get(feature_key, "N/A")
                    if isinstance(value, (int, float)) and value != "N/A":
                        formatted_row.append(f"{value:.4f}")
                    else:
                        formatted_row.append(str(value))
            else:
                # 使用原有逻辑
                for key in ordered_keys:
                    value = candidate.get(key, "N/A")
                    if isinstance(value, (int, float)) and value != "N/A":
                        formatted_row.append(f"{value:.4f}")
                    else:
                        formatted_row.append(str(value))
            
            md_table += "| " + " | ".join(formatted_row) + " |\n"
        
        md_table += "\n"
        
        return md_table
    
    def _build_llm_prompt(self, background_description: str, training_table: str, candidate_table: str, num_candidates: int, feature_promot: str) -> str:
        """构建发送给LLM的prompt"""
        prompt = f"""you are a material science expert, helping to conduct material discovery and optimization. Please use your domain knowledge to select the most valuable candidate materials based on the provided training data and candidate materials.

## background description:
{background_description}

## feature and target description:
{feature_promot}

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
            api_key = os.getenv('openai_api_key')
            base_url = os.getenv('base_url')
            if not api_key:
                raise ValueError("未找到OPENAI_API_KEY环境变量")
            
            # 初始化OpenAI客户端
            client = OpenAI(api_key=api_key, base_url=base_url)
            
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
    
    def _save_results_to_csv(self, enhanced_candidates: List[Dict], model_id: str, current_evaluation_id: str, feature_names: List[str], llm_response: str) -> str:
        """
        将知识增强推理结果保存为CSV文件，只保存LLM选中的候选材料
        
        Args:
            enhanced_candidates: 增强后的候选材料列表
            model_id: 模型ID
            current_evaluation_id: 当前评估ID
            feature_names: 特征名称列表
            llm_response: LLM的原始回复
            
        Returns:
            保存的CSV文件路径
        """
        try:
            # 解析LLM回复，提取推荐的候选材料
            import json
            import re
            
            # 提取JSON部分
            json_match = re.search(r'```json\s*(.*?)\s*```', llm_response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = llm_response.strip()
            
            try:
                llm_result = json.loads(json_str)
                recommended_candidates = llm_result.get("recommended_candidates", [])
            except:
                logger.warning("无法解析LLM回复，保存所有候选材料")
                recommended_candidates = []
            
            # 如果LLM没有推荐结果，则不保存
            if not recommended_candidates:
                logger.info("LLM未提供有效推荐，跳过CSV保存")
                return ""
            
            # 创建candidate_id到候选材料的映射
            candidate_map = {}
            for candidate in enhanced_candidates:
                candidate_id = str(candidate.get("candidate_index", candidate.get("rank", "")))
                candidate_map[candidate_id] = candidate
            
            # 准备CSV数据，只包含LLM推荐的候选材料
            csv_data = []
            
            for rec in recommended_candidates:
                candidate_id = str(rec.get("candidate_id", ""))
                if candidate_id not in candidate_map:
                    continue
                    
                candidate = candidate_map[candidate_id]
                row_data = {}
                
                # 1. 样品索引
                row_data['sample_index'] = candidate_id
                
                # 2. 原始特征值
                if 'features' in candidate and isinstance(candidate['features'], dict):
                    # 从features字典中提取特征
                    for feature_name in candidate['features']:
                        row_data[feature_name] = candidate['features'][feature_name]
                else:
                    # 从其他字段中提取特征（查找original_开头的字段）
                    for key, value in candidate.items():
                        if key.startswith('original_'):
                            feature_name = key.replace('original_', '')
                            row_data[feature_name] = value
                
                # 3. LLM推荐信息
                row_data['llm_rank'] = rec.get('rank', 'N/A')
                row_data['llm_reasoning'] = rec.get('reasoning', 'N/A')
                
                csv_data.append(row_data)
            
            if not csv_data:
                logger.info("没有有效的LLM推荐数据，跳过CSV保存")
                return ""
            
            # 创建DataFrame
            df = pd.DataFrame(csv_data)
            
            # 设置正确的保存路径：activate_learning/model_id/
            output_dir = Path("trained_models") / model_id / "active_learning" / current_evaluation_id 
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 生成CSV文件路径
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            csv_filename = f"knowledge_enhanced_reasoning_selected_candidates.csv"
            csv_path = output_dir / csv_filename
            
            # 保存CSV文件
            df.to_csv(csv_path, index=False, encoding='utf-8')
            
            logger.info(f"LLM选中的候选材料已保存到: {csv_path}")
            print(f"LLM选中的候选材料已保存到: {csv_path}")
            print(f"共保存了 {len(df)} 个LLM推荐的候选材料")
            
            return str(csv_path),csv_data
            
        except Exception as e:
            logger.error(f"保存LLM选中候选材料的CSV文件失败: {e}")
            print(f"保存LLM选中候选材料的CSV文件失败: {e}")
            return "" 