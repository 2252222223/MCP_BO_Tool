#!/usr/bin/env python3
"""
Simple test script for multi-user isolation functionality without dependencies.
"""

import os
import re
from pathlib import Path


def get_user_models_dir(user_id: str = None) -> str:
    """
    Get user-specific models directory with security cleaning.
    (Copied from mcp_server.py for testing)
    """
    if user_id is None or user_id.strip() == "":
        user_id = "default"

    # Clean user ID to prevent path traversal attacks
    user_id = re.sub(r'[^\w\-_]', '_', user_id)

    user_dir = Path("trained_models") / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    return str(user_dir)


def _detect_url_format(url: str) -> str:
    """
    Detect file format from URL path.
    (Copied from data_utils.py for testing)
    """
    from urllib.parse import urlparse
    parsed = urlparse(url)
    path = parsed.path.lower()

    if path.endswith(('.xlsx', '.xls')):
        return 'excel'
    elif path.endswith('.tsv'):
        return 'tsv'
    elif path.endswith(('.csv', '.txt')):
        return 'csv'
    else:
        return 'csv'


def test_user_directory_creation():
    """Test that user directories are created correctly."""
    print("Testing user directory creation...")

    # Test with different user IDs
    user_dirs = []
    test_users = ["user1", "user2", "user_with_special-chars", "user@domain.com", None]

    for user_id in test_users:
        user_dir = get_user_models_dir(user_id)
        user_dirs.append(user_dir)
        print(f"  User ID: {user_id} -> Directory: {user_dir}")

        # Check that directory exists
        assert Path(user_dir).exists(), f"Directory {user_dir} was not created"

    # Check that different users get different directories
    unique_dirs = set(user_dirs)
    expected_unique = len([u for u in test_users if u is not None]) + 1  # +1 for None -> "default"
    assert len(unique_dirs) == expected_unique, f"Expected {expected_unique} unique directories, got {len(unique_dirs)}"

    print("✅ User directory creation test passed!")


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
        print(f"  Dangerous ID: '{dangerous_id}' -> Cleaned: '{user_dir}'")

        # Check that the path doesn't contain dangerous sequences
        assert ".." not in user_dir, f"Path traversal sequence found in {user_dir}"
        assert user_dir.startswith("trained_models/"), f"Directory should start with trained_models/, got {user_dir}"

    print("✅ Security cleaning test passed!")


def test_url_format_detection():
    """Test URL format detection functionality."""
    print("\nTesting URL format detection...")

    # Test URL format detection
    test_urls = [
        ("https://example.com/data.csv", "csv"),
        ("https://example.com/data.xlsx", "excel"),
        ("https://example.com/data.tsv", "tsv"),
        ("https://example.com/data.txt", "csv"),
        ("https://example.com/data", "csv"),  # Default
    ]

    for url, expected_format in test_urls:
        detected_format = _detect_url_format(url)
        print(f"  URL: {url} -> Format: {detected_format}")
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
            print(f"  ✅ Safe path for user '{user_id}': {user_dir}")
        except ValueError:
            print(f"  ❌ Unsafe path for user '{user_id}': {user_dir}")
            raise AssertionError(f"User directory {user_dir} is outside of base directory {base_path}")

    print("✅ Path safety test passed!")


def test_directory_isolation():
    """Test that different users get different directories."""
    print("\nTesting directory isolation...")

    users = ["alice", "bob", "charlie"]
    user_dirs = {}

    for user in users:
        user_dir = get_user_models_dir(user)
        user_dirs[user] = user_dir
        print(f"  User '{user}' -> Directory: {user_dir}")

    # Verify all directories are different
    all_dirs = list(user_dirs.values())
    unique_dirs = set(all_dirs)

    assert len(unique_dirs) == len(all_dirs), f"Directories should be unique: {user_dirs}"

    print("✅ Directory isolation test passed!")


def main():
    """Run all tests."""
    print("Running multi-user isolation tests...\n")

    try:
        test_user_directory_creation()
        test_security_cleaning()
        test_url_format_detection()
        test_path_safety()
        test_directory_isolation()

        print("\n🎉 All tests passed! Multi-user support is working correctly.")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())