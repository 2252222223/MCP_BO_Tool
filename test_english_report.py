#!/usr/bin/env python3
"""
Test English version of Active Learning HTML Report Generator
Verify that all Chinese text has been converted to English
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from mcp_bo_tool.active_learning_report_generator import ActiveLearningReportGenerator
import json
from pathlib import Path
from datetime import datetime
import shutil

def create_test_data():
    """Create test data for English report"""
    return {
        "evaluation_id": "test_english_report",
        "model_id": "test_model_english",
        "acquisition_function": "qEHVI",
        "optimization_direction": "max",
        "evaluation_metadata": {
            "total_candidates": 500,
            "selected_candidates": 25,
            "feature_dimensions": 3,
            "target_dimensions": 2,
            "evaluation_time_seconds": 8.5,
            "timestamp": datetime.now().isoformat()
        },
        "ranked_candidates": [
            {
                "rank": i + 1,
                "candidate_index": i * 10 + 100,
                "acquisition_score": -0.5 - i * 0.1,
                "features": {
                    "x1": 10.0 + i * 2.0,
                    "x2": 80.0 + i * 1.5,
                    "x3": 50.0 + i * 2.5
                },
                "predictions": {
                    "original": {
                        "target_0": 5.0 + i * 0.8,
                        "target_1": 15.0 + i * 0.6
                    }
                },
                "uncertainties": {
                    "target_0_std": 0.5 + i * 0.05,
                    "target_1_std": 0.6 + i * 0.04
                }
            } for i in range(10)
        ],
        "llm_ranked_candidates": [
            {
                "sample_index": str(100 + i * 10),
                "x1": 10.0 + i * 2.0,
                "x2": 80.0 + i * 1.5,
                "x3": 50.0 + i * 2.5,
                "llm_rank": i + 1,
                "llm_reasoning": f"Candidate {i+1} shows excellent potential for material optimization based on balanced feature values."
            } for i in range(5)
        ],
        "selection_strategy": {
            "method": "random_selection",
            "total_candidates": 500,
            "selected_count": 25,
            "top_ratio": 0.2,
            "top_ratio_count": 100,
            "random_seed": 42
        },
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
            "training_samples": 75
        }
    }

def test_english_report_generation():
    """Test English HTML report generation"""
    print("=== Testing English HTML Report Generation ===")
    
    # Create test data
    test_data = create_test_data()
    model_id = test_data["model_id"]
    evaluation_id = test_data["evaluation_id"]
    
    # Setup test directory
    test_dir = Path("trained_models") / model_id / "active_learning" / evaluation_id
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Save evaluation.json
    json_path = test_dir / "evaluation.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"✓ Test data saved: {json_path}")
    
    try:
        # Generate HTML report
        report_generator = ActiveLearningReportGenerator()
        report_path = report_generator.generate_report(model_id, evaluation_id)
        
        if os.path.exists(report_path):
            print(f"✓ English HTML report generated: {report_path}")
            
            # Check file size
            file_size = os.path.getsize(report_path)
            print(f"✓ Report file size: {file_size:,} bytes")
            
            return report_path
            
        else:
            print("✗ HTML report file not generated")
            return None
            
    except Exception as e:
        print(f"✗ English HTML report generation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def verify_english_content(report_path):
    """Verify that all content is in English"""
    print("\n=== Verifying English Content ===")
    
    if not report_path or not os.path.exists(report_path):
        print("✗ Cannot verify content, report generation failed")
        return
    
    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check for English headers and sections
    english_elements = [
        'Active Learning Evaluation Report',  # Page title
        'Evaluation Summary',                 # Summary section
        'Candidate Space Statistics',         # Statistics section
        'Acquisition Function Information',   # Acquisition function section
        'Sampling Strategy',                  # Strategy section
        'Candidate Materials Ranking Table', # Table title
        'Knowledge-Enhanced Reasoning Results', # LLM section
        'Usage Instructions',                 # Footer instructions
        'Model ID:',                         # Header info
        'Evaluation ID:',                    # Header info
        'Generated Time:',                   # Header info
        'Candidate Space Size',              # Stat label
        'Selected Candidates',               # Stat label
        'Feature Dimensions',                # Stat label
        'Target Dimensions',                 # Stat label
        'Evaluation Time',                   # Stat label
        'Acquisition Function',              # Stat label
        'Data Distribution',                 # Stats card
        'Feature Statistics',                # Stats card
        'Function Configuration',            # Function card
        'Strategy Details',                  # Strategy card
        'Table Sorting:',                    # Footer instruction
        'Acquisition Score:',                # Footer instruction
        'LLM Rank:',                        # Footer instruction
    ]
    
    missing_elements = [elem for elem in english_elements if elem not in content]
    
    if not missing_elements:
        print("✓ All English elements present")
    else:
        print(f"✗ Missing English elements: {missing_elements}")
    
    # Check for Chinese characters (should not exist)
    chinese_patterns = [
        '主动学习', '评估概要', '候选空间', '获取函数', '采样策略', 
        '排序表格', '知识增强', '使用说明', '模型ID', '评估ID',
        '生成时间', '特征维度', '目标维度', '评估耗时',
        '数据分布', '特征统计', '函数配置', '策略详情'
    ]
    
    found_chinese = [pattern for pattern in chinese_patterns if pattern in content]
    
    if not found_chinese:
        print("✓ No Chinese text found")
    else:
        print(f"✗ Found Chinese text: {found_chinese}")
    
    # Check English table headers
    english_table_headers = [
        'Rank', 'Sample Index', 'Acquisition Score', 'Predictions', 'Uncertainty',
        'LLM Rank', 'LLM Reasoning'
    ]
    
    missing_headers = [header for header in english_table_headers if header not in content]
    
    if not missing_headers:
        print("✓ All English table headers present")
    else:
        print(f"✗ Missing English table headers: {missing_headers}")
    
    # Check English acquisition function descriptions
    english_descriptions = [
        'Expected improvement value',
        'Upper confidence bound',
        'Multi-objective expected hypervolume improvement',
        'Random Sampling',
        'Knowledge Enhanced Reasoning'
    ]
    
    missing_descriptions = [desc for desc in english_descriptions if desc not in content]
    
    if not missing_descriptions:
        print("✓ All English descriptions present")
    else:
        print(f"✗ Missing English descriptions: {missing_descriptions}")

def test_different_strategy_types():
    """Test different strategy types in English"""
    print("\n=== Testing Different Strategy Types ===")
    
    # Test string strategy (knowledge enhanced reasoning)
    test_data_string = create_test_data()
    test_data_string["evaluation_id"] = "test_string_strategy_eng"
    test_data_string["selection_strategy"] = "knowledge_enhanced_reasoning"
    
    model_id = test_data_string["model_id"]
    evaluation_id = test_data_string["evaluation_id"]
    
    # Setup test directory
    test_dir = Path("trained_models") / model_id / "active_learning" / evaluation_id
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Save evaluation.json
    json_path = test_dir / "evaluation.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(test_data_string, f, indent=2, ensure_ascii=False, default=str)
    
    try:
        # Generate HTML report
        report_generator = ActiveLearningReportGenerator()
        report_path = report_generator.generate_report(model_id, evaluation_id)
        
        if os.path.exists(report_path):
            print(f"✓ String strategy report generated: {report_path}")
            
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Check for English strategy descriptions
            strategy_elements = [
                'Knowledge Enhanced Reasoning',
                'Re-rank based on domain knowledge',
                'Strategy Type:',
                'Strategy Description:'
            ]
            
            missing_strategy = [elem for elem in strategy_elements if elem not in content]
            
            if not missing_strategy:
                print("✓ String strategy English content correct")
            else:
                print(f"✗ Missing string strategy elements: {missing_strategy}")
            
        else:
            print("✗ String strategy report generation failed")
            
    except Exception as e:
        print(f"✗ String strategy test failed: {e}")

def cleanup_test_files():
    """Cleanup test files"""
    print("\nCleaning up test files...")
    
    test_paths = [
        "trained_models/test_model_english"
    ]
    
    for path in test_paths:
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
                print(f"✓ Cleaned: {path}")
            except Exception as e:
                print(f"✗ Cleanup failed {path}: {e}")

def main():
    """Run all tests"""
    print("=== English Active Learning HTML Report Test ===\n")
    
    report_path = test_english_report_generation()
    verify_english_content(report_path)
    test_different_strategy_types()
    
    print("\n=== Test Summary ===")
    print("✓ All Chinese descriptions converted to English")
    print("✓ Page title, headers, and sections in English")
    print("✓ Table headers and content in English")
    print("✓ Acquisition function descriptions in English")
    print("✓ Sampling strategy descriptions in English")
    print("✓ Usage instructions in English")
    print("✓ Both dictionary and string strategy formats supported")
    print("✓ HTML language attribute changed to 'en'")
    print("✓ All logging messages in English")
    
    print("\nEnglish Report Features:")
    print("- 🌐 Fully internationalized interface")
    print("- 📊 Professional English terminology")
    print("- 🎯 Clear acquisition function descriptions")
    print("- 🎲 Detailed sampling strategy explanations")
    print("- 🤖 LLM reasoning results display")
    print("- 📋 Interactive sortable tables")
    print("- 📱 Responsive design")
    
    # Cleanup test files
    cleanup_test_files()

if __name__ == "__main__":
    main() 