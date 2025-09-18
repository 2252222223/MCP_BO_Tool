# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
This is a Bayesian Optimization MCP (Model Context Protocol) Tool that provides Gaussian Process Regression and Active Learning functionality. The project implements machine learning models for multi-objective optimization, particularly focusing on Gaussian Process models with uncertainty quantification.

## Core Architecture

### Main Components
- **MCP Server** (`src/mcp_bo_tool/mcp_server.py`): FastMCP-based server providing 8 core tool functions for model training, prediction, and management
- **Training Engine** (`src/mcp_bo_tool/training.py`): Handles model training with Optuna hyperparameter optimization and cross-validation
- **Prediction Engine** (`src/mcp_bo_tool/prediction.py`): Provides batch and real-time inference with uncertainty quantification
- **GP Wrapper** (`src/mcp_bo_tool/gp_wrapper.py`): Core Gaussian Process implementation using BoTorch/GPyTorch
- **Active Learning Engine** (`src/mcp_bo_tool/active_learning.py`): Implements acquisition functions (EI, UCB, PI, qEHVI, qNEHVI) for candidate selection
- **Model Manager** (`src/mcp_bo_tool/model_manager.py`): Unified model storage, versioning, and metadata tracking

### Key Features
- Multi-objective Gaussian Process regression
- Active learning with multiple acquisition functions
- Safe model persistence with parameter-only saving (v2.1 format)
- Automatic uncertainty quantification
- Knowledge-enhanced reasoning capabilities
- Seed selection for experimental design

## Development Setup

### Environment Management
The project uses `uv` for dependency management:
```bash
# Install dependencies
uv sync

# Activate virtual environment  
source .venv/bin/activate

# Install in development mode
uv pip install -e .
```

### Running the MCP Server
```bash
# Start the MCP server
python -m mcp_bo_tool.mcp_server

# Or run main entry point
python main.py
```

### Data Requirements
- Training data should be in CSV format with feature columns and target columns
- Candidate spaces for active learning should follow the same feature format
- Models are saved to `trained_models/` directory with metadata and safe serialization

## Model Types and Usage

### Gaussian Process Models
- Primary focus on GP regression with BoTorch/GPyTorch backend
- Supports both single and multi-objective optimization
- Automatic feature scaling and outcome standardization
- Safe model saving using parameters only (no pickle objects)

### Model Persistence
- **Safe Format (v2.1)**: Saves only parameters, architecture info, and training data
- **Backward Compatible**: Can load older formats with migration guidance
- **Security**: Uses `weights_only=True` for PyTorch loading when possible

## Important Notes

### Type Checking
The project has extensive pyright configuration with many type checking rules disabled at the module level:
```python
# pyright: reportGeneralTypeIssues=false
# pyright: reportOptionalMemberAccess=false  
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
```

### File Structure
- All main code is in `src/mcp_bo_tool/`
- Models are stored in `trained_models/`
- Reports are generated in `reports/`
- Data files are in project root (CSV format)

### Testing
Currently no formal test suite exists. Manual testing is done through the MCP server tools and example scripts.

### Dependencies
Core dependencies include numpy, pandas, torch, botorch, gpytorch, optuna, scikit-learn, fastmcp. Full dependency list is in `uv.lock`.