#!/usr/bin/env python3
"""
Simple script to run the FastAPI server with MCP integration
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path to import fastapi_server
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

if __name__ == "__main__":
    # Import and run the FastAPI server
    from fastapi_server import main
    
    print("Starting MCP BO Tool FastAPI Server...")
    print("Server will be available at: http://localhost:8080")
    print("MCP HTTP endpoint: http://localhost:8080/mcp")
    print("SSE info endpoint: http://localhost:8080/sse")
    print("File downloads: http://localhost:8080/download/file/{path}")
    print("Static reports: http://localhost:8080/static/{path}")
    print("Health check: http://localhost:8080/health")
    print("API docs: http://localhost:8080/docs")
    print("")
    
    main()