# Prediction Experiment Report

**Generated on:** 2025-07-17 05:50:03  
**Experiment Name:** c618bdf8-133b-4d6e-8639-749fca113941  
**Model ID:** `d8ba2ae0-dcb8-4aea-b439-66d8a9e948df`  
**Output Directory:** `trained_models/d8ba2ae0-dcb8-4aea-b439-66d8a9e948df/predictions/c618bdf8-133b-4d6e-8639-749fca113941`

## Executive Summary

This report documents a comprehensive machine learning prediction experiment conducted using a pre-trained regression model. The experiment involved preprocessing input data, making predictions, and providing detailed statistical analysis of the prediction results.

### Key Results
- **Number of Predictions:** 1
- **Feature Count:** 4
- **Target Count:** 1
- **Model Type:** Regression
- **Processing Time:** 0.007 seconds

---

## 1. Experiment Setup

### 1.1 Input Data Information

| Parameter | Value |
|-----------|-------|
| Number of Samples | 1 |
| Number of Features | 4 |
| Number of Targets | 1 |
| Data Shape | N/A |
| Data Type | Numerical (floating-point) |
| Preprocessing Applied | No |

### 1.2 Feature Information

**Input Features (4 columns):**
`layer_thickness`, `hatch_distance`, `laser_power`, `laser_velocity`

**Target Variables (1 column):**
`target`

### 1.3 Model Information

| Component | Details |
|-----------|---------|
| **Model Type** | Regression Model |
| **Model ID** | `d8ba2ae0-dcb8-4aea-b439-66d8a9e948df` |
| **Framework** | Gaussian Process (PyTorch/GPyTorch) |
| **Prediction Method** | Posterior mean estimation |

---

## 2. Prediction Results

### 2.1 Prediction Statistics

No prediction statistics available.

---

## 3. Generated Files

| File | Description |
|------|-------------|
| `01_original_data.csv` | Original input data as provided |
| `02_processed_features.csv` | Features after preprocessing/normalization |
| `error_info.txt` | Prediction data file |
| `prediction_experiment_report.md` | This detailed experiment report |
| `prediction_report.html` | Interactive HTML report |

---

## 4. Detailed Prediction Results

This section provides a comprehensive view of each prediction with corresponding input features and confidence scores.

### Feature Values and Predictions

| Sample | layer_thickness | hatch_distance | laser_power | laser_velocity | Prediction | Confidence |
|--------|--------|--------|--------|--------|-----------|----------|

### Interpretation Guide

- **Prediction Values**: Continuous numerical predictions representing the target variable
- **Confidence Scores**: Range from 0.0 (low confidence) to 1.0 (high confidence)
  - **≥0.8**: High confidence - Very reliable predictions
  - **0.5-0.8**: Medium confidence - Moderately reliable
  - **<0.5**: Low confidence - Review recommended


---

*Report generated on 2025-07-17 05:50:03*
*MCP Gaussian Process Tool - Prediction Experiment Report*
