# Gaussian Process Training Report

**Generated on:** 2025-09-10 14:57:03  
**Model ID:** `0e5052af-d0a6-4b62-b60b-fb600febde42`  
**Model Folder:** `trained_models/0e5052af-d0a6-4b62-b60b-fb600febde42`

## Executive Summary

This report documents a comprehensive Gaussian Process training experiment conducted for academic research and reproducibility purposes. The experiment involved hyperparameter optimization and cross-validated model training with detailed performance analysis, data validation, and hyperparameter evaluation including kernel parameters and uncertainty quantification.

### Key Results
### 🎯 关键性能指标

- **R²分数 (R² Score):** -1.207109 (±1.255295)
- **平均绝对误差 (Mean Absolute Error):** 0.764659 (±0.142078)
- **均方误差 (Mean Squared Error):** 1.163944 (±0.474972)
- **均方根误差 (Root Mean Squared Error):** 1.056889 (±0.216635)

- **交叉验证折数:** 5
- **数据集规模:** 37 样本, 8 特征

### ⚙️ 最优超参数

- **n_models:** 2
- **models:** [{'lengthscales': [[2.838010444410421, 1.8414698208023024, 0.215115061952432, 0.4354691359468064, 0.4598277149573506, 2.589286944670692, 3.8338945081311975, 3.833894508131184]], 'kernel_type': 'RBFKernel', 'noise_variance': 0.0726561113438839, 'mean_constant': -0.10946327235271326, 'mean_type': 'ConstantMean', 'outcome_means': [[6.00120553851436e-17]], 'outcome_stdvs': [[1.0137937550497034]], 'model_index': 0}, {'lengthscales': [[0.9294245952794494, 0.5924476748739647, 0.5940983771254675, 2.9204842871783354, 2.905410791416302, 1.5412308559813814, 2.511862206594945, 2.5118622065949663]], 'kernel_type': 'RBFKernel', 'noise_variance': 0.035992643320667414, 'mean_constant': -0.33914528561113877, 'mean_type': 'ConstantMean', 'outcome_means': [[1.1402290523177283e-16]], 'outcome_stdvs': [[1.0137937550497031]], 'model_index': 1}]
- **lengthscales_summary:** {'mean': 1.9096118208779498, 'std': 1.2036766990735803, 'min': 0.215115061952432, 'max': 3.8338945081311975}
- **noise_variances_summary:** {'mean': 0.05432437733227566, 'std': 0.018331734011608244, 'min': 0.035992643320667414, 'max': 0.0726561113438839}
- **target_dimension:** 2
- **outcome_transform:** True
- **n_parameters:** 7

- **训练时间:** 1.13 秒

---

## 1. Experimental Setup

### 1.1 Dataset Information

| Parameter | Value |
|-----------|-------|
| Data Shape | {'n_samples': 37, 'n_features': 8} |
| Number of Targets | 2 |

### 1.2 Training Configuration

| Parameter | Value |
|-----------|-------|
| Task Type | Regression |

### 1.3 Hardware and Software Environment

- **Python Version:** 3.8+
- **Machine Learning Framework:** PyTorch, GPyTorch
- **Data Processing:** pandas, numpy
- **Hyperparameter Optimization:** Optuna
- **Device:** CPU

---

## 2. Data Processing and Validation

### 2.1 Data Loading and Initial Inspection

The training data was loaded from `./know_data.xlsx` and underwent comprehensive preprocessing to ensure model compatibility and optimal performance.

**Input Features (N/A columns):**
`Li`, `Mn(II)`, `Mn(III)`, `Mn(IV)`, `Ti`, `Nb`, `O`, `F`

**Target Variables (2 columns):**
`1st discharge`, `20th`


### 2.2 Data Preprocessing Pipeline

The data underwent comprehensive preprocessing to optimize GP model performance and ensure consistent data quality.

#### 2.2.1 Feature Preprocessing

**Preprocessing Method**: StandardScaler (Z-score normalization)

```python
# Feature transformation: X_scaled = (X - μ) / σ
# Where μ = mean, σ = standard deviation
X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
```

**Preprocessing Benefits for GP:**
- **Kernel Isotropy**: Equal importance to all input dimensions
- **Lengthscale Interpretability**: Normalized lengthscales are comparable
- **Numerical Stability**: Prevents overflow/underflow in kernel computations
- **Optimization Efficiency**: Improves convergence of marginal likelihood

### 2.3 Feature Engineering

### 2.3 Feature Selection and Engineering

#### 2.3.1 Feature Selection Strategy

**Approach**: Comprehensive feature utilization with GP-specific considerations

Gaussian Process models handle features through:
- **Automatic Relevance Determination (ARD)**: Individual lengthscales per feature
- **Kernel Design**: Appropriate kernel selection for feature types
- **Dimensionality Handling**: Effective high-dimensional inference
- **Feature Interactions**: Captured through kernel functions

#### 2.3.2 Feature Engineering Pipeline

**Current Features**: All original features retained for maximum information preservation
**Categorical Encoding**: One-hot encoding or embedding for categorical variables
**Missing Value Strategy**: Imputation or GP-specific missing data handling
**Feature Scaling**: Standardization to improve kernel performance
**Dimensionality**: ARD kernels provide automatic feature relevance assessment


### 2.4 Data Quality Assessment

**Status**: No comprehensive validation performed

Basic data checks were conducted during preprocessing to ensure model compatibility. For academic reproducibility, future experiments should include comprehensive data quality analysis including:

- Missing value assessment and handling strategies
- Outlier detection using statistical methods (IQR, Z-score)
- Feature correlation analysis (Pearson, Spearman, Kendall)
- Multicollinearity detection using Variance Inflation Factor (VIF)
- Feature distribution analysis (normality tests, skewness evaluation)
- Sample balance verification for classification tasks

**Recommendation**: Enable data validation (`validate_data=True`) in future training runs to ensure data quality standards for academic publication and experimental reproducibility.

---

## 3. Hyperparameter Optimization

### 3.1 Hyperparameter Search Space

The optimization process systematically explored GP-specific hyperparameters designed to balance model flexibility and generalization:

| Parameter | Range/Options | Description |
|-----------|---------------|-------------|
| kernel_lengthscale | 0.1-10.0 (log scale) | Characteristic length scale of the kernel function |
| kernel_outputscale | 0.1-10.0 (log scale) | Output scale (variance) of the kernel function |
| noise_variance | 1e-06-1.0 (log scale) | Observation noise variance |
| mean_constant | -5.0-5.0 (linear scale) | Constant mean function value |
| kernel_type | ['RBF', 'Matern', 'Linear', 'Periodic'] | Type of kernel function used |

### 3.2 Optimization Algorithm and Strategy

**Optimization Strategy:**
- **Marginal Likelihood Maximization**: GP hyperparameters optimized via log marginal likelihood

### 3.3 Best Parameters Found

```json
{
  "n_models": 2,
  "models": [
    {
      "lengthscales": [
        [
          2.838010444410421,
          1.8414698208023024,
          0.215115061952432,
          0.4354691359468064,
          0.4598277149573506,
          2.589286944670692,
          3.8338945081311975,
          3.833894508131184
        ]
      ],
      "kernel_type": "RBFKernel",
      "noise_variance": 0.0726561113438839,
      "mean_constant": -0.10946327235271326,
      "mean_type": "ConstantMean",
      "outcome_means": [
        [
          6.00120553851436e-17
        ]
      ],
      "outcome_stdvs": [
        [
          1.0137937550497034
        ]
      ],
      "model_index": 0
    },
    {
      "lengthscales": [
        [
          0.9294245952794494,
          0.5924476748739647,
          0.5940983771254675,
          2.9204842871783354,
          2.905410791416302,
          1.5412308559813814,
          2.511862206594945,
          2.5118622065949663
        ]
      ],
      "kernel_type": "RBFKernel",
      "noise_variance": 0.035992643320667414,
      "mean_constant": -0.33914528561113877,
      "mean_type": "ConstantMean",
      "outcome_means": [
        [
          1.1402290523177283e-16
        ]
      ],
      "outcome_stdvs": [
        [
          1.0137937550497031
        ]
      ],
      "model_index": 1
    }
  ],
  "lengthscales_summary": {
    "mean": 1.9096118208779498,
    "std": 1.2036766990735803,
    "min": 0.215115061952432,
    "max": 3.8338945081311975
  },
  "noise_variances_summary": {
    "mean": 0.05432437733227566,
    "std": 0.018331734011608244,
    "min": 0.035992643320667414,
    "max": 0.0726561113438839
  },
  "target_dimension": 2,
  "outcome_transform": true,
  "n_parameters": 7
}
```

### 3.4 GP Hyperparameter Analysis


- **Lengthscales**: Control feature sensitivity and smoothness assumptions
- **Output Scale**: Determines signal variance and model confidence
- **Noise Level**: Balances data fitting vs. generalization
- **Kernel Choice**: Defines function space and inductive bias

## 4. Final Model Training

### 4.1 Cross-Validation Training

The final model was trained using 5-fold cross-validation with optimized hyperparameters. Training metrics and validation results were recorded comprehensively.

### 4.2 Training Results

| Metric | Value |
|--------|-------|
### Cross-Validation Performance Metrics

| Metric | Mean ± Std | Min | Max |
|--------|------------|-----|-----|
| MAE | 0.764659 ± 0.142078 | 0.567734 | 0.962291 |
| MSE | 1.163944 ± 0.474972 | 0.597038 | 1.981283 |
| R2 | -1.207109 ± 1.255295 | -3.248592 | 0.134716 |
| RMSE | 1.056889 ± 0.216635 | 0.772682 | 1.407581 |



#### Fold-wise Results

#### Detailed Fold-wise Performance

| Fold | MAE | MSE | R2 | RMSE |
|------|---------|---------|---------|---------|
| 1 | 0.881217 | 1.229194 | -0.089002 | 1.108690 |
| 2 | 0.742301 | 1.211627 | 0.134716 | 1.100739 |
| 3 | 0.567734 | 0.597038 | -3.248592 | 0.772682 |
| 4 | 0.962291 | 1.981283 | -0.881093 | 1.407581 |
| 5 | 0.669752 | 0.800579 | -1.951574 | 0.894751 |

#### Statistical Summary

| Metric | Mean | Std Dev | Min | Max | 95% CI |
|--------|------|---------|-----|-----|--------|
| MAE | 0.764659 | 0.142078 | 0.567734 | 0.962291 | [0.640122, 0.889196] |
| MSE | 1.163944 | 0.474972 | 0.597038 | 1.981283 | [0.747613, 1.580275] |
| R2 | -1.207109 | 1.255295 | -3.248592 | 0.134716 | [-2.307423, -0.106795] |
| RMSE | 1.056889 | 0.216635 | 0.772682 | 1.407581 | [0.867000, 1.246777] |

### 4.3 Model Performance Visualization

#### Training Performance Analysis

The cross-validation analysis demonstrates the model's predictive performance through scatter plots comparing predicted versus actual values.

<div style="text-align: center; margin: 20px 0;">
    <img src="cross_validation_data/cross_validation_scatter.png" alt="Cross-Validation Scatter Plot" style="max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
    <p style="font-style: italic; color: #666; margin-top: 10px;">Cross-Validation: Predicted vs Actual Values</p>
</div>


<div style="text-align: center; margin: 20px 0;">
    <img src="cross_validation_data/cross_validation_scatter_normalized.png" alt="Normalized Cross-Validation Scatter Plot" style="max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
    <p style="font-style: italic; color: #666; margin-top: 10px;">Cross-Validation Results on Normalized Data</p>
</div>


<div style="text-align: center; margin: 20px 0;">
    <img src="cross_validation_data/cross_validation_scatter_original.png" alt="Original Scale Cross-Validation Scatter Plot" style="max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
    <p style="font-style: italic; color: #666; margin-top: 10px;">Cross-Validation Results on Original Scale</p>
</div>



---

## 5. Model Architecture and Configuration

### 5.1 Gaussian Process Configuration

The final model uses a Gaussian Process with the following specifications:

| Component | Configuration |
|-----------|---------------|
| Kernel Type | RBF |
| Mean Function | Constant |
| Likelihood | Gaussian |
| Inducing Points | N/A |
| GP Implementation | GPyTorch |
| Optimization Method | Adam |

### 5.2 Kernel Configuration

Kernel configuration details not available.

### 5.3 Training Parameters

| Parameter | Value |
|-----------|-------|
| Task Type | Regression |

---

## 6. Conclusions and Future Work

### 6.1 Key Findings

2. **Hyperparameter Optimization**: Systematic optimization improved model performance and uncertainty quantification
4. **Uncertainty Quantification**: GP provides principled uncertainty estimates for predictions

### 6.2 Reproducibility

This experiment is fully reproducible using the following artifacts:
- **Cross-Validation Data**: `trained_models/0e5052af-d0a6-4b62-b60b-fb600febde42/cross_validation_data/`

### 6.3 Technical Implementation

- **Framework**: PyTorch and GPyTorch for scalable GP implementation
- **Inference**: Exact GP inference with Cholesky decomposition or approximate methods
- **Optimization**: Adam optimizer for marginal likelihood maximization
- **Kernel Design**: Modular kernel construction with automatic differentiation
- **Uncertainty Quantification**: Predictive mean and variance estimation
- **Scalability**: Inducing point methods for large datasets

---

## Appendix

### A.1 System Information

- **Generation Time**: 2025-09-10 14:57:03
- **Model ID**: `0e5052af-d0a6-4b62-b60b-fb600febde42`
- **Training System**: Gaussian Process MCP Tool
- **Report Version**: 2.0 (Enhanced for GP)

### A.2 File Structure

```
0e5052af-d0a6-4b62-b60b-fb600febde42/
├── preprocessing_pipeline.pkl
├── evaluation_metrics.csv
├── processed_data.csv
├── processed_features.csv
├── processed_target.csv
├── raw_data.csv
├── cross_validation_results.json
├── gp_model_metadata.json
├── metadata.json
├── preprocessing_info.json
├── training_report.json
├── training_summary.json
├── cross_validation_data/
│   ├── 0e5052af-d0a6-4b62-b60b-fb600febde42_cv_predictions_original.csv
│   ├── 0e5052af-d0a6-4b62-b60b-fb600febde42_cv_predictions_processed.csv
│   ├── 0e5052af-d0a6-4b62-b60b-fb600febde42_cv_scatter_plot.png
│   ├── 0e5052af-d0a6-4b62-b60b-fb600febde42_original_data.csv
│   ├── 0e5052af-d0a6-4b62-b60b-fb600febde42_preprocessed_data.csv
│   ├── cross_validation_scatter.png
│   ├── cross_validation_scatter_normalized.png
│   ├── cross_validation_scatter_original.png
└── academic_report.md               # This report
```

### A.3 Data Files and JSON Artifacts

The following JSON files contain detailed intermediate data for reproducibility:

- **Model Directory**: Complete model artifacts saved

---

*This report was automatically generated by the Enhanced Gaussian Process MCP Tool for academic research and reproducibility purposes.*
