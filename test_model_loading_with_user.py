#!/usr/bin/env python3
"""Test script with proper user ID support."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from mcp_bo_tool.prediction import PredictionEngine
from mcp_bo_tool.model_manager import ModelManager

def test_model_loading_with_user():
    """Test model loading with user ID context."""

    # 指定用户ID
    user_id = "10004"
    user_models_dir = f"trained_models/{user_id}"

    print(f"Initializing prediction engine for user {user_id}...")
    # 使用用户特定的模型目录创建PredictionEngine
    prediction_engine = PredictionEngine(models_dir=user_models_dir)

    # 测试模型ID
    model_id = "16256f53-d68a-43f1-8a07-f7fc8cf733dc"

    # 测试特征值
    feature_values = [1.0, 2.0, 3.0, 4.0, 5.0]
    feature_names = ["Na content", "M1 content", "M2 content", "Si content", "sgNumber"]

    try:
        print(f"Testing prediction with model {model_id} for user {user_id}...")

        result = prediction_engine.predict_from_values(
            model_id=model_id,
            feature_values=feature_values,
            feature_names=feature_names,
            include_confidence=True,
            save_intermediate_files=False,
            generate_report=False
        )

        print("✅ User-aware model loading and prediction successful!")
        print(f"User ID: {user_id}")
        print(f"Prediction: {result.get('predictions', 'N/A')}")

        if 'confidence_intervals' in result and result['confidence_intervals']:
            print(f"Confidence intervals: {result['confidence_intervals']}")

        return True

    except Exception as e:
        print(f"❌ User-aware model loading/prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_loading_with_user()
    sys.exit(0 if success else 1)