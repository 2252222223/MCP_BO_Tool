#!/usr/bin/env python3
"""
Test script for URL data loading functionality.
"""

import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from mcp_bo_tool.data_utils import DataProcessor
    import pandas as pd

    def test_url_loading():
        """Test loading data from a public URL."""
        print("Testing URL data loading...")

        processor = DataProcessor()

        # Test with a simple CSV URL (using a well-known public dataset)
        test_url = "https://raw.githubusercontent.com/datasets/iris/master/data/iris.csv"

        try:
            print(f"  Loading data from: {test_url}")
            df = processor.load_data(test_url)

            print(f"  ✅ Successfully loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
            print(f"  Columns: {list(df.columns)}")

            # Basic validation
            assert df.shape[0] > 0, "Dataset should have rows"
            assert df.shape[1] > 0, "Dataset should have columns"

            print("✅ URL loading test passed!")
            return True

        except Exception as e:
            print(f"  ❌ URL loading failed: {e}")
            return False

    def test_url_format_detection():
        """Test URL format detection."""
        print("\nTesting URL format detection...")

        processor = DataProcessor()

        test_cases = [
            ("https://example.com/data.csv", "csv"),
            ("https://example.com/file.xlsx", "excel"),
            ("https://example.com/dataset.tsv", "tsv"),
            ("https://example.com/data.txt", "csv"),
            ("https://example.com/data", "csv"),
        ]

        for url, expected in test_cases:
            detected = processor._detect_url_format(url)
            print(f"  {url} -> {detected}")
            assert detected == expected, f"Expected {expected}, got {detected}"

        print("✅ URL format detection test passed!")

    def main():
        """Run all URL tests."""
        print("Running URL data loading tests...\n")

        success = True

        try:
            test_url_format_detection()

            # Only test actual URL loading if network is available
            if test_url_loading():
                print("\n🎉 All URL tests passed!")
            else:
                print("\n⚠️ URL loading test failed (possibly due to network issues)")
                success = False

        except Exception as e:
            print(f"\n❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
            success = False

        return 0 if success else 1

except ImportError as e:
    print(f"❌ Import failed: {e}")
    print("This test requires the mcp_bo_tool package dependencies.")
    print("You can still verify URL support by checking the data_utils.py code.")

    def main():
        return 1

if __name__ == "__main__":
    exit(main())