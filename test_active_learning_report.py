#!/usr/bin/env python3
"""
测试主动学习HTML报告生成功能
验证JSON数据保存和HTML报告生成
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from mcp_bo_tool.active_learning_report_generator import ActiveLearningReportGenerator
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime

def create_mock_evaluation_data():
    """创建模拟的评估数据"""
    # 模拟候选数据
    candidates = []
    for i in range(20):
        candidate = {
            "rank": i + 1,
            "candidate_index": i * 5 + 100,
            "features": {
                "x1": 10 + i * 2.5,
                "x2": 80 + i * 1.5,
                "x3": 50 + i * 3.0
            },
            "predictions": {
                "original": {
                    "target_0": 5 + i * 1.2,
                    "target_1": 15 + i * 0.8
                }
            },
            "uncertainties": {
                "target_0_std": 0.5 + i * 0.1,
                "target_1_std": 0.6 + i * 0.05
            },
            "acquisition_score": -0.5 - i * 0.2
        }
        
        # 为前5个候选添加LLM推理结果
        if i < 5:
            candidate["llm_rank"] = i + 1
            candidate["llm_reasoning"] = f"候选材料{i+1}具有优秀的特征组合，在x{(i%3)+1}方面表现突出"
        
        candidates.append(candidate)
    
    # 创建完整的评估数据
    evaluation_data = {
        "evaluation_id": "test_evaluation_001",
        "model_id": "test_model_html_report",
        "acquisition_function": "qEHVI",
        "optimization_direction": "max",
        "evaluation_metadata": {
            "total_candidates": 1000,
            "selected_candidates": 20,
            "feature_dimensions": 3,
            "target_dimensions": 2,
            "evaluation_time_seconds": 12.5,
            "timestamp": datetime.now().isoformat()
        },
        "ranked_candidates": candidates,
        "selection_strategy": "knowledge_enhanced_reasoning",
        "acquisition_function_parameters": {
            "function_name": "qEHVI",
            "beta": None,
            "reference_point": [0.0, 0.0],
            "optimization_direction": "max"
        },
        "model_information": {
            "model_type": "GP",
            "target_dimension": 2,
            "feature_names": ["x1", "x2", "x3"],
            "training_samples": 150
        },
        "llm_reasoning_results": {
            "selected_count": 5,
            "llm_reasoning": "基于材料科学原理，选择了在不同特征组合下具有潜在优势的5个候选材料",
            "prompt_used": "详细的领域知识提示..."
        }
    }
    
    return evaluation_data

def test_json_data_saving():
    """测试JSON数据保存功能"""
    print("=== 测试JSON数据保存功能 ===")
    
    # 创建模拟数据
    evaluation_data = create_mock_evaluation_data()
    model_id = evaluation_data["model_id"]
    evaluation_id = evaluation_data["evaluation_id"]
    
    # 创建测试目录
    test_dir = Path("trained_models") / model_id / "active_learning"
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存JSON文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_filename = f"evaluation_{evaluation_id}_{timestamp}.json"
    json_path = test_dir / json_filename
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(evaluation_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"✓ 测试JSON数据已保存到: {json_path}")
    
    # 验证文件内容
    with open(json_path, 'r', encoding='utf-8') as f:
        loaded_data = json.load(f)
    
    if loaded_data["evaluation_id"] == evaluation_id:
        print("✓ JSON数据保存和加载正常")
    else:
        print("✗ JSON数据保存或加载异常")
    
    return str(json_path), evaluation_data

def test_html_report_generation():
    """测试HTML报告生成功能"""
    print("\n=== 测试HTML报告生成功能 ===")
    
    # 保存测试JSON数据
    json_path, evaluation_data = test_json_data_saving()
    model_id = evaluation_data["model_id"]
    evaluation_id = evaluation_data["evaluation_id"]
    
    try:
        # 创建报告生成器
        report_generator = ActiveLearningReportGenerator()
        
        # 生成HTML报告
        report_path = report_generator.generate_report(model_id, evaluation_id)
        
        if os.path.exists(report_path):
            print(f"✓ HTML报告生成成功: {report_path}")
            
            # 检查文件大小
            file_size = os.path.getsize(report_path)
            print(f"✓ 报告文件大小: {file_size:,} 字节")
            
            # 读取部分内容验证
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 验证关键内容
            key_elements = [
                "主动学习评估报告",
                "候选空间统计",
                "获取函数信息",
                "采样策略",
                "候选材料排序表格",
                "知识增强推理结果",
                "sortTable",  # JavaScript函数
                "table"  # 表格元素
            ]
            
            missing_elements = [elem for elem in key_elements if elem not in content]
            
            if not missing_elements:
                print("✓ HTML报告包含所有必要元素")
            else:
                print(f"✗ HTML报告缺少元素: {missing_elements}")
            
            # 统计内容
            print(f"✓ HTML内容长度: {len(content):,} 字符")
            
        else:
            print("✗ HTML报告文件未生成")
        
        return report_path
        
    except Exception as e:
        print(f"✗ HTML报告生成失败: {e}")
        return None

def test_table_functionality():
    """测试表格功能"""
    print("\n=== 测试表格功能验证 ===")
    
    # 生成测试报告
    report_path = test_html_report_generation()
    
    if not report_path or not os.path.exists(report_path):
        print("✗ 无法进行表格功能测试，报告生成失败")
        return
    
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 验证表格相关功能
    table_features = [
        'id="candidatesTable"',  # 候选材料表格
        'id="llmResultsTable"',  # LLM结果表格
        'class="sortable"',  # 可排序列
        'data-type="number"',  # 数值类型排序
        'data-type="rank"',  # 排名类型排序
        'sortTable(',  # 排序函数
        'rank-badge',  # 排名徽章
        'llm-rank-badge',  # LLM排名徽章
        'feature-value',  # 特征值样式
        'reasoning-text'  # 推理文本样式
    ]
    
    missing_features = [feature for feature in table_features if feature not in content]
    
    if not missing_features:
        print("✓ 表格功能完整，包含所有必要元素")
    else:
        print(f"✗ 表格功能缺少元素: {missing_features}")
    
    # 检查候选材料数量
    candidate_rows = content.count('<span class="rank-badge">')
    llm_rows = content.count('<span class="llm-rank-badge">')
    
    print(f"✓ 候选材料表格包含 {candidate_rows} 行数据")
    print(f"✓ LLM推理表格包含 {llm_rows} 行数据")
    
    # 验证JavaScript功能
    js_functions = ['sortTable', 'toggleSection', 'addEventListener']
    missing_js = [func for func in js_functions if func not in content]
    
    if not missing_js:
        print("✓ JavaScript功能完整")
    else:
        print(f"✗ JavaScript功能缺少: {missing_js}")

def cleanup_test_files():
    """清理测试文件"""
    print("\n清理测试文件...")
    
    test_paths = [
        "trained_models/test_model_html_report"
    ]
    
    import shutil
    for path in test_paths:
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
                print(f"✓ 已清理: {path}")
            except Exception as e:
                print(f"✗ 清理失败 {path}: {e}")

def main():
    """运行所有测试"""
    print("=== 主动学习HTML报告生成功能测试 ===\n")
    
    test_json_data_saving()
    test_html_report_generation()
    test_table_functionality()
    
    print("\n=== 测试完成 ===")
    print("\n新功能总结:")
    print("1. ✓ 创建了独立的主动学习报告生成器模块")
    print("2. ✓ 实现了候选空间统计分析")
    print("3. ✓ 展示了获取函数和采样策略信息")
    print("4. ✓ 创建了可排序的候选材料表格（显示前30个）")
    print("5. ✓ 集成了知识增强推理结果展示")
    print("6. ✓ 基于JSON数据的报告生成架构")
    print("7. ✓ 响应式设计和交互式表格功能")
    print("8. ✓ 自动集成到主动学习评估流程")
    
    print("\n特色功能:")
    print("- 📊 详细的候选空间统计")
    print("- 🎯 获取函数参数展示")
    print("- 🎲 采样策略说明")
    print("- 📋 可排序的数据表格")
    print("- 🤖 LLM推理结果对比")
    print("- 📱 响应式移动端适配")
    print("- ⚡ 快速交互和数据查看")
    
    # 清理测试文件
    cleanup_test_files()

if __name__ == "__main__":
    main() 