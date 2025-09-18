#!/usr/bin/env python3
"""
Hybrid Server - FastAPI + MCP on Single Port

This server provides:
1. MCP server functionality on /mcp endpoint
2. File download service for trained_models directory  
3. Static file serving for HTML reports
4. Health check and API endpoints

All services run on a single port (8080) with proper MCP integration.
"""

import logging
import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles  
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Import the MCP server
from src.mcp_bo_tool.mcp_server import mcp
from src.mcp_bo_tool.config import BASE_URL
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MCP BO Tool Hybrid Server",
    description="Bayesian Optimization MCP Tool with integrated file services",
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

# Ensure directories exist
TRAINED_MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Mount static files for HTML reports
if TRAINED_MODELS_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(TRAINED_MODELS_DIR)), name="static")

if TRAINED_MODELS_DIR.exists():
    app.mount("/models", StaticFiles(directory=str(TRAINED_MODELS_DIR)), name="models")


@app.get("/")
async def root():
    """Root endpoint with service information"""
    return {
        "service": "MCP BO Tool Hybrid Server",
        "version": "1.0.0",
        "endpoints": {
            "mcp": "/mcp",
            "download": "/download/file/{file_path}",
            "health": "/health",
            "static_reports": "/static/",
            "models_browser": "/models/"
        },
        "description": "Bayesian Optimization MCP Tool with integrated MCP and file services"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "trained_models_dir": str(TRAINED_MODELS_DIR),
        "models_exist": TRAINED_MODELS_DIR.exists(),
        "reports_dir": str(REPORTS_DIR),
        "reports_exist": REPORTS_DIR.exists(),
        "mcp_status": "integrated"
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


# Global MCP server task
mcp_server_task = None


async def start_mcp_server():
    """Start MCP server as background task"""
    global mcp_server_task
    try:
        logger.info("Starting MCP server on port 8080...")
        
        # Create a separate event loop for MCP server
        def run_mcp():
            # Use streamable-http transport on the same port
            mcp.run(transport="streamable-http", host="0.0.0.0", port=8080)
            
        # Run MCP server in background
        loop = asyncio.get_event_loop()
        mcp_server_task = loop.run_in_executor(None, run_mcp)
        
        logger.info("MCP server started successfully")
        
    except Exception as e:
        logger.error(f"Failed to start MCP server: {e}")
        raise


@app.on_event("startup")
async def startup_event():
    """FastAPI startup event"""
    logger.info("Starting Hybrid Server...")
    logger.info("Starting MCP server subprocess...")
    
    # Start MCP server in background
    def start_mcp_in_thread():
        success = start_mcp_subprocess()
        if success:
            logger.info("MCP server subprocess started successfully")
        else:
            logger.error("Failed to start MCP server subprocess")
    
    # Start MCP server in a separate thread
    mcp_thread = threading.Thread(target=start_mcp_in_thread, daemon=True)
    mcp_thread.start()


@app.on_event("shutdown") 
async def shutdown_event():
    """FastAPI shutdown event"""
    logger.info("Shutting down Hybrid Server...")
    stop_mcp_subprocess()


# MCP Integration using subprocess + proxy approach
import subprocess
import threading
import time
import httpx
from fastapi import Response

mcp_process = None
MCP_PORT = 8081

def start_mcp_subprocess():
    """Start MCP server as subprocess on different port"""
    global mcp_process
    try:
        # Start MCP server on port 8081 (different from FastAPI)
        cmd = ["python", "simple_mcp_server.py", "--port", str(MCP_PORT), "--host", "0.0.0.0"]
        mcp_process = subprocess.Popen(cmd, cwd=".")
        logger.info(f"MCP server subprocess started on port {MCP_PORT}")
        
        # Wait a moment for server to start
        time.sleep(2)
        return True
    except Exception as e:
        logger.error(f"Failed to start MCP subprocess: {e}")
        return False


def stop_mcp_subprocess():
    """Stop MCP server subprocess"""
    global mcp_process
    if mcp_process:
        mcp_process.terminate()
        mcp_process.wait()
        logger.info("MCP server subprocess stopped")


@app.api_route("/mcp", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"])
@app.api_route("/mcp/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"])
async def mcp_proxy(request: Request, path: str = ""):
    """
    MCP proxy endpoint - forwards requests to MCP server subprocess
    
    This approach proxies requests to the MCP server running on port 8081
    """
    try:
        # Get request data
        body = await request.body()
        headers = dict(request.headers)
        method = request.method
        
        # Remove host header to avoid conflicts
        headers.pop('host', None)
        headers.pop('content-length', None)
        
        # Construct target URL
        target_url = f"http://localhost:{MCP_PORT}/mcp"
        if path:
            target_url = f"http://localhost:{MCP_PORT}/mcp/{path}"
        
        logger.info(f"Proxying MCP Request: {method} {target_url}")
        
        # Forward request to MCP server
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.request(
                method=method,
                url=target_url,
                content=body,
                headers=headers
            )
            
            # Forward response back
            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=dict(response.headers)
            )
        
    except httpx.ConnectError:
        logger.error("Cannot connect to MCP server - is it running?")
        return Response(
            content="MCP server not available",
            status_code=503,
            media_type="text/plain"
        )
    except Exception as e:
        logger.error(f"Error in MCP proxy: {str(e)}")
        return Response(
            content=f"MCP proxy error: {str(e)}",
            status_code=500,
            media_type="text/plain"
        )


def main():
    """Main function to start the hybrid server"""
    logger.info("Starting Hybrid Server with integrated MCP and FastAPI...")
    logger.info(f"Trained models directory: {TRAINED_MODELS_DIR.absolute()}")
    logger.info(f"Reports directory: {REPORTS_DIR.absolute()}")
    logger.info("Services available:")
    logger.info("  - MCP server: http://localhost:8080/mcp")
    logger.info("  - File downloads: http://localhost:8080/download/file/{path}")
    logger.info("  - Static reports: http://localhost:8080/static/{path}")
    logger.info("  - API docs: http://localhost:8080/docs")
    
    # Run the server
    uvicorn.run(
        "hybrid_server:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        log_level="info",
        access_log=True
    )


if __name__ == "__main__":
    main()