#!/usr/bin/env python3
"""
FastAPI Server with MCP Integration and File Download Service

This server provides:
1. MCP server on /sse endpoint using Server-Sent Events
2. Static file serving for HTML reports 
3. File download service for trained_models directory
4. Health check endpoint
"""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Import the MCP server
from src.mcp_bo_tool.mcp_server import mcp

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MCP BO Tool Server",
    description="Bayesian Optimization MCP Tool with file download services",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
TRAINED_MODELS_DIR = Path("./trained_models")
REPORTS_DIR = Path("./reports")
BASE_URL = "http://localhost:8080"

# Ensure directories exist
TRAINED_MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Mount static files for HTML reports from trained_models directory
if TRAINED_MODELS_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(TRAINED_MODELS_DIR)), name="static")

# Mount trained_models directory for easy browsing (alternative endpoint)
if TRAINED_MODELS_DIR.exists():
    app.mount("/models", StaticFiles(directory=str(TRAINED_MODELS_DIR)), name="models")


@app.get("/")
async def root():
    """Root endpoint with service information"""
    return {
        "service": "MCP BO Tool Server",
        "version": "1.0.0",
        "endpoints": {
            "mcp_sse": "/sse",
            "download": "/download/file/{file_path}",
            "health": "/health",
            "static_reports": "/static/",
            "models_browser": "/models/"
        },
        "description": "Bayesian Optimization MCP Tool with file download services"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "trained_models_dir": str(TRAINED_MODELS_DIR),
        "models_exist": TRAINED_MODELS_DIR.exists(),
        "reports_dir": str(REPORTS_DIR),
        "reports_exist": REPORTS_DIR.exists()
    }


@app.get("/download/file/{file_path:path}")
async def download_file(file_path: str):
    """
    Download files from trained_models directory
    
    Args:
        file_path: Relative path to file within trained_models directory
        
    Returns:
        FileResponse with the requested file
    """
    # Construct full file path
    full_path = TRAINED_MODELS_DIR / file_path
    
    # Security check: ensure path is within trained_models directory
    try:
        resolved_path = full_path.resolve()
        trained_models_resolved = TRAINED_MODELS_DIR.resolve()
        
        # Check if the resolved path is within the trained_models directory
        if not str(resolved_path).startswith(str(trained_models_resolved)):
            raise HTTPException(status_code=403, detail="Access denied: Path outside allowed directory")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid file path: {str(e)}")
    
    # Check if file exists
    if not resolved_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    
    # Check if it's a file (not directory)
    if not resolved_path.is_file():
        raise HTTPException(status_code=400, detail=f"Path is not a file: {file_path}")
    
    # Return file
    return FileResponse(
        path=str(resolved_path),
        filename=resolved_path.name,
        media_type='application/octet-stream'
    )


@app.get("/list/models")
async def list_model_files():
    """List all files in the trained_models directory"""
    if not TRAINED_MODELS_DIR.exists():
        return {"files": [], "message": "Trained models directory does not exist"}
    
    files = []
    for item in TRAINED_MODELS_DIR.rglob("*"):
        if item.is_file():
            relative_path = item.relative_to(TRAINED_MODELS_DIR)
            files.append({
                "path": str(relative_path),
                "name": item.name,
                "size": item.stat().st_size,
                "download_url": f"{BASE_URL}/download/file/{relative_path}"
            })
    
    return {"files": files, "count": len(files)}


@app.get("/list/reports")
async def list_report_files():
    """List all files in the reports directory"""
    if not REPORTS_DIR.exists():
        return {"files": [], "message": "Reports directory does not exist"}
    
    files = []
    for item in REPORTS_DIR.rglob("*"):
        if item.is_file():
            relative_path = item.relative_to(REPORTS_DIR)
            files.append({
                "path": str(relative_path),
                "name": item.name,
                "size": item.stat().st_size,
                "static_url": f"{BASE_URL}/static/{relative_path}",
                "download_url": f"{BASE_URL}/download/file/../reports/{relative_path}"
            })
    
    return {"files": files, "count": len(files)}


# Create custom MCP endpoint that handles streamable HTTP properly
@app.api_route("/mcp/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"])
async def mcp_endpoint(request: Request, path: str = ""):
    """
    MCP endpoint for streamable HTTP transport
    
    This endpoint properly handles MCP communication over HTTP streaming
    """
    try:
        # Create a streamable HTTP app from FastMCP
        from fastmcp.server.http import create_streamable_http_app
        
        # Create the streamable HTTP app with proper configuration
        # Use the correct server attribute
        mcp_server = getattr(mcp, 'server', getattr(mcp, '_server', None))
        if mcp_server is None:
            raise ValueError("Cannot access MCP server instance")
            
        streamable_app = create_streamable_http_app(
            mcp_server,
            "/mcp"  # Base path for the MCP server
        )
        
        # Forward the request to the streamable HTTP app
        return await streamable_app(request.scope, request.receive, request._send)
        
    except Exception as e:
        logger.error(f"Error in MCP streamable HTTP endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"MCP server error: {str(e)}")

# For backward compatibility, also provide SSE endpoint information
@app.get("/sse")
async def sse_info():
    """
    SSE endpoint information
    
    The MCP server is now available at /mcp endpoint using streamable HTTP transport.
    """
    return {
        "message": "MCP server is available at /mcp endpoint",
        "endpoint": "/mcp",
        "transport": "streamable-http",
        "note": "Use /mcp for MCP communication with StreamableHTTPServerParams"
    }


def main():
    """Main function to start the FastAPI server"""
    logger.info("Starting FastAPI server with MCP integration...")
    logger.info(f"Trained models directory: {TRAINED_MODELS_DIR.absolute()}")
    logger.info(f"Reports directory: {REPORTS_DIR.absolute()}")
    
    # Run the server
    uvicorn.run(
        "fastapi_server:app",
        host="0.0.0.0",
        port=8080,
        reload=False,  # Set to True for development
        log_level="info",
        access_log=True
    )


if __name__ == "__main__":
    main()