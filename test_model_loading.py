#!/usr/bin/env python3
"""Test script to verify that model loading works correctly."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from mcp_bo_tool.prediction import PredictionEngine
from mcp_bo_tool.model_manager import ModelManager

def test_model_loading():
    """Test that the model can be loaded and used for prediction."""

    # Initialize the prediction engine
    print("Initializing prediction engine...")
    prediction_engine = PredictionEngine()

    # Test model ID
    model_id = "16256f53-d68a-43f1-8a07-f7fc8cf733dc"

    # Test feature values (from the model metadata, this model expects 5 features)
    feature_values = [1.0, 2.0, 3.0, 4.0, 5.0]  # Na content, M1 content, M2 content, Si content, sgNumber
    feature_names = ["Na content", "M1 content", "M2 content", "Si content", "sgNumber"]

    try:
        print(f"Testing prediction with model {model_id}...")

        # Test prediction
        result = prediction_engine.predict_from_values(
            model_id=model_id,
            feature_values=feature_values,
            feature_names=feature_names,
            include_confidence=True,
            save_intermediate_files=False,
            generate_report=False
        )

        print("✓ Model loading and prediction successful!")
        print(f"Prediction: {result['predictions']}")

        if 'confidence_intervals' in result and result['confidence_intervals']:
            print(f"Confidence intervals: {result['confidence_intervals']}")

        return True

    except Exception as e:
        print(f"✗ Model loading/prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_loading()
    sys.exit(0 if success else 1)