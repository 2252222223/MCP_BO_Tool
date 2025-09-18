#!/usr/bin/env python3
"""
Test script for multi-user isolation functionality.

This script tests that different users have separate model directories
and cannot access each other's models.
"""

import os
import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from mcp_bo_tool.mcp_server import get_user_models_dir, get_user_id
from mcp_bo_tool.model_manager import ModelManager
from mcp_bo_tool.data_utils import DataProcessor


def test_user_directory_creation():
    """Test that user directories are created correctly."""
    print("Testing user directory creation...")

    # Test with different user IDs
    user_dirs = []
    test_users = ["user1", "user2", "user_with_special-chars", "user@domain.com", None]

    for user_id in test_users:
        user_dir = get_user_models_dir(user_id)
        user_dirs.append(user_dir)
        print(f"User ID: {user_id} -> Directory: {user_dir}")

        # Check that directory exists
        assert Path(user_dir).exists(), f"Directory {user_dir} was not created"

    # Check that different users get different directories
    unique_dirs = set(user_dirs)
    expected_unique = len([u for u in test_users if u is not None]) + 1  # +1 for None -> "default"
    assert len(unique_dirs) == expected_unique, f"Expected {expected_unique} unique directories, got {len(unique_dirs)}"

    print("✅ User directory creation test passed!")


def test_user_isolation():
    """Test that different users have isolated model managers."""
    print("\nTesting user isolation...")

    # Create model managers for different users
    user1_dir = get_user_models_dir("user1")
    user2_dir = get_user_models_dir("user2")

    manager1 = ModelManager(user1_dir)
    manager2 = ModelManager(user2_dir)

    # Check that they have different base directories
    assert manager1.models_dir != manager2.models_dir, "Model managers should have different directories"

    # List models for each user (should be empty initially)
    models1 = manager1.list_models()
    models2 = manager2.list_models()

    print(f"User1 models: {len(models1)}")
    print(f"User2 models: {len(models2)}")

    print("✅ User isolation test passed!")


def test_security_cleaning():
    """Test that user IDs are properly cleaned for security."""
    print("\nTesting security cleaning...")

    # Test potentially dangerous user IDs
    dangerous_ids = [
        "../../../etc/passwd",
        "user/../../secret",
        "user\\..\\..\\windows",
        "user with spaces",
        "user@domain.com",
        "user-with-dashes_and_underscores",
    ]

    for dangerous_id in dangerous_ids:
        user_dir = get_user_models_dir(dangerous_id)
        print(f"Dangerous ID: {dangerous_id} -> Cleaned: {user_dir}")

        # Check that the path doesn't contain dangerous sequences
        assert ".." not in user_dir, f"Path traversal sequence found in {user_dir}"
        assert user_dir.startswith("trained_models/"), f"Directory should start with trained_models/, got {user_dir}"

    print("✅ Security cleaning test passed!")


def test_url_data_loading():
    """Test URL data source functionality."""
    print("\nTesting URL data loading...")

    # Create a data processor
    processor = DataProcessor()

    # Test URL format detection
    test_urls = [
        ("https://example.com/data.csv", "csv"),
        ("https://example.com/data.xlsx", "excel"),
        ("https://example.com/data.tsv", "tsv"),
        ("https://example.com/data.txt", "csv"),
        ("https://example.com/data", "csv"),  # Default
    ]

    for url, expected_format in test_urls:
        detected_format = processor._detect_url_format(url)
        print(f"URL: {url} -> Format: {detected_format}")
        assert detected_format == expected_format, f"Expected {expected_format}, got {detected_format}"

    print("✅ URL format detection test passed!")


def test_path_safety():
    """Test that paths are safe and within expected boundaries."""
    print("\nTesting path safety...")

    base_path = Path("trained_models").resolve()

    test_user_ids = ["user1", "user2", "../malicious", "user/subdir", None]

    for user_id in test_user_ids:
        user_dir = get_user_models_dir(user_id)
        user_path = Path(user_dir).resolve()

        # Check that user directory is within the base trained_models directory
        try:
            user_path.relative_to(base_path)
            print(f"✅ Safe path for user '{user_id}': {user_dir}")
        except ValueError:
            print(f"❌ Unsafe path for user '{user_id}': {user_dir}")
            raise AssertionError(f"User directory {user_dir} is outside of base directory {base_path}")

    print("✅ Path safety test passed!")


def main():
    """Run all tests."""
    print("Running multi-user isolation tests...\n")

    try:
        test_user_directory_creation()
        test_user_isolation()
        test_security_cleaning()
        test_url_data_loading()
        test_path_safety()

        print("\n🎉 All tests passed! Multi-user support is working correctly.")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()