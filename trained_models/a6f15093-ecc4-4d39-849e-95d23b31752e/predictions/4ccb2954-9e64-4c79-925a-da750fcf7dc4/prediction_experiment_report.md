# Prediction Experiment Report

**Generated on:** 2025-07-17 06:57:39  
**Experiment Name:** 4ccb2954-9e64-4c79-925a-da750fcf7dc4  
**Model ID:** `a6f15093-ecc4-4d39-849e-95d23b31752e`  
**Output Directory:** `trained_models/a6f15093-ecc4-4d39-849e-95d23b31752e/predictions/4ccb2954-9e64-4c79-925a-da750fcf7dc4`

## Executive Summary

This report documents a comprehensive machine learning prediction experiment conducted using a pre-trained regression model. The experiment involved preprocessing input data, making predictions, and providing detailed statistical analysis of the prediction results.

### Key Results
- **Number of Predictions:** 1
- **Feature Count:** 4
- **Target Count:** 1
- **Model Type:** Regression
- **Processing Time:** 0.462 seconds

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
| **Model ID** | `a6f15093-ecc4-4d39-849e-95d23b31752e` |
| **Framework** | Gaussian Process (PyTorch/GPyTorch) |
| **Prediction Method** | Posterior mean estimation |

---

## 2. Prediction Results

### 2.1 Prediction Statistics


#### Single Target Prediction Statistics

**Target: target**

| Statistic | Value |
|-----------|-------|
| Mean Prediction | 0.165287 |
| Standard Deviation | 0.000000 |
| Minimum Prediction | 0.165287 |
| Maximum Prediction | 0.165287 |
| Prediction Range | 0.000000 |
| Median | 0.165287 |
| 25th Percentile | 0.165287 |
| 75th Percentile | 0.165287 |


---

## 3. Generated Files

| File | Description |
|------|-------------|
| `01_original_data.csv` | Original input data as provided |
| `02_processed_features.csv` | Features after preprocessing/normalization |
| `03_predictions_processed_scale.csv` | Predictions in processed/normalized scale |
| `04_predictions_original_scale.csv` | Predictions transformed back to original scale |
| `05_confidence_scores.csv` | Confidence/uncertainty scores for each prediction |
| `06_combined_results.csv` | All data combined: features + predictions + confidence |
| `prediction_experiment_report.md` | This detailed experiment report |
| `prediction_report.html` | Interactive HTML report |

---

## 4. Detailed Prediction Results

This section provides a comprehensive view of each prediction with corresponding input features and confidence scores.

### Feature Values and Predictions

| Sample | layer_thickness | hatch_distance | laser_power | laser_velocity | Prediction | Confidence |
|--------|--------|--------|--------|--------|-----------|----------|
| **#1** | 35.000 | 80.000 | 130.000 | 80.000 | 0.1653 | 0.858 |

### Interpretation Guide

- **Prediction Values**: Continuous numerical predictions representing the target variable
- **Confidence Scores**: Range from 0.0 (low confidence) to 1.0 (high confidence)
  - **≥0.8**: High confidence - Very reliable predictions
  - **0.5-0.8**: Medium confidence - Moderately reliable
  - **<0.5**: Low confidence - Review recommended


---

## 5. Confidence Analysis

### 5.1 Confidence Calculation Method

**Regression Confidence Calculation:**
- **Primary Method**: Predictive variance from Gaussian Process posterior distribution
- **Formula**: `confidence = 1 / (1 + predictive_variance)`
- **Range**: 0-1, where higher values indicate more confident predictions
- **Multi-target Handling**: For models with multiple targets, confidence is averaged across all targets
- **Uncertainty Quantification**: GP naturally provides principled uncertainty estimates

**Technical Details:**
- Gaussian Process provides both mean prediction and variance estimate
- Predictive variance quantifies model uncertainty at each point
- Low variance → High confidence (model is certain)
- High variance → Low confidence (model is uncertain)

### 5.2 Confidence Statistics

**Mean Confidence:** 0.858  
**Standard Deviation:** 0.000  
**Min Confidence:** 0.858  
**Max Confidence:** 0.858  

### 5.3 Confidence Distribution

| Confidence Level | Count | Percentage | Description |
|------------------|-------|------------|-------------|
| High (≥0.8) | 1 | 100.0% | Very reliable predictions |
| Medium (0.5-0.8) | 0 | 0.0% | Moderately reliable predictions |
| Low (<0.5) | 0 | 0.0% | Uncertain predictions - review recommended |

### 5.4 Confidence Interpretation Guide

**For Gaussian Process Models:**
- **High Confidence (≥0.8)**: Low predictive variance, model is certain about predictions
- **Medium Confidence (0.5-0.8)**: Moderate predictive variance, reliable for most applications
- **Low Confidence (<0.5)**: High predictive variance, may indicate:
  - Input data far from training distribution
  - Sparse training data in local regions
  - High observation noise in the data
  - Model extrapolating beyond known regions



---

*Report generated on 2025-07-17 06:57:39*
*MCP Gaussian Process Tool - Prediction Experiment Report*
