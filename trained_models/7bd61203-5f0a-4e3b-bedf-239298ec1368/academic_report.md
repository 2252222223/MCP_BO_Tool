# Gaussian Process Training Report

**Generated on:** 2025-09-10 14:48:29  
**Model ID:** `7bd61203-5f0a-4e3b-bedf-239298ec1368`  
**Model Folder:** `trained_models/7bd61203-5f0a-4e3b-bedf-239298ec1368`

## Executive Summary

This report documents a comprehensive Gaussian Process training experiment conducted for academic research and reproducibility purposes. The experiment involved hyperparameter optimization and cross-validated model training with detailed performance analysis, data validation, and hyperparameter evaluation including kernel parameters and uncertainty quantification.

### Key Results
### 🎯 关键性能指标

- **R²分数 (R² Score):** 0.221134 (±0.840620)
- **平均绝对误差 (Mean Absolute Error):** 0.641867 (±0.416347)
- **均方误差 (Mean Squared Error):** 0.895419 (±1.294230)
- **均方根误差 (Root Mean Squared Error):** 0.765834 (±0.555804)

- **交叉验证折数:** 5
- **数据集规模:** 20 样本, 6 特征

### ⚙️ 最优超参数

- **n_models:** 2
- **models:** [{'lengthscales': [[0.4113200215473391, 0.5006262308640593, 0.5087350189155417, 0.17937085341211373, 0.5016229190371988, 0.5023647832465764]], 'kernel_type': 'RBFKernel', 'noise_variance': 0.007435642517896725, 'mean_constant': 0.33762703768613683, 'mean_type': 'ConstantMean', 'outcome_means': [[4.718447854656915e-16]], 'outcome_stdvs': [[1.025978352085154]], 'model_index': 0}, {'lengthscales': [[0.4113200215473391, 0.5006262308640593, 0.5087350189155417, 0.17937085341211373, 0.5016229190371988, 0.5023647832465764]], 'kernel_type': 'RBFKernel', 'noise_variance': 0.007435642517896725, 'mean_constant': 0.33762703768613683, 'mean_type': 'ConstantMean', 'outcome_means': [[4.718447854656915e-16]], 'outcome_stdvs': [[1.025978352085154]], 'model_index': 1}]
- **lengthscales_summary:** {'mean': 0.4340066378371381, 'std': 0.11875841297163145, 'min': 0.17937085341211373, 'max': 0.5087350189155417}
- **noise_variances_summary:** {'mean': 0.007435642517896725, 'std': 0.0, 'min': 0.007435642517896725, 'max': 0.007435642517896725}
- **target_dimension:** 2
- **outcome_transform:** True
- **n_parameters:** 7

- **训练时间:** 3.41 秒

---

## 1. Experimental Setup

### 1.1 Dataset Information

| Parameter | Value |
|-----------|-------|
| Data Shape | {'n_samples': 20, 'n_features': 6} |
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

The training data was loaded from `./know_point.xlsx` and underwent comprehensive preprocessing to ensure model compatibility and optimal performance.

**Input Features (N/A columns):**
`Fe`, `Ni`, `Co`, `Cr`, `V`, `Cu`

**Target Variables (2 columns):**
`TEC`, `TEC2`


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

Comprehensive data validation was performed using multiple statistical methods to ensure dataset quality and suitability for machine learning model training. The validation framework employed established statistical techniques for thorough data quality assessment.

#### 2.4.1 Overall Quality Metrics

| Metric | Value | Threshold | Interpretation |
|--------|-------|-----------|----------------|
| Overall Data Quality Score | 0/100 | ≥80 (Excellent), ≥60 (Good) | Poor - Significant issues require resolution |
| Quality Level | Poor | - | Categorical assessment |
| Ready for Training | No | Yes | Model training readiness |
| Critical Issues | 15 | 0 | Data integrity problems |
| Warnings | 0 | <5 | Minor data quality concerns |

#### 2.4.2 Validation Methodology and Results

| Check Name | Method Used | Status | Issues Found | Key Findings |
|------------|-------------|--------|-------------|-------------|
| Feature Names | Statistical Analysis | ✅ PASSED | 0 | No issues |
| Data Dimensions | Statistical Analysis | ❌ FAILED | 1 | 1 issues found |
| Multi Target Variables | Statistical Analysis | ✅ PASSED | 1 | 1 issues found |
| Data Leakage Tec | Statistical Analysis | ❌ FAILED | 2 | 2 issues found |
| Data Leakage Tec2 | Statistical Analysis | ❌ FAILED | 2 | 2 issues found |
| Sample Balance Tec | Statistical Analysis | ✅ PASSED | 1 | 1 issues found |
| Sample Balance Tec2 | Statistical Analysis | ✅ PASSED | 1 | 1 issues found |
| Feature Correlations | Pearson/Spearman/Kendall | ❌ FAILED | 2 | 7 high correlations |
| Multicollinearity Detection | Variance Inflation Factor (VIF) | ❌ FAILED | 2 | 6 high VIF; avg=1000.00 |
| Feature Distributions | Shapiro-Wilk, Jarque-Bera, D'Agostino | ❌ FAILED | 6 | 0 distribution issues |


#### 2.4.2.1 Feature Correlation Analysis

**Methodology**: Pearson, Spearman, and Kendall correlation coefficients were computed for all feature pairs. The correlation threshold was set at |r| ≥ 0.7.

**Results**: 7 feature pairs exceeded the correlation threshold, indicating potential redundancy in the feature space.

**Feature Classification**:
Continuous Features: Fe, Co, Cr, TEC2
Categorical Features: Ni, V, Cu
Target Feature: TEC

**Statistical Findings**:
**Continuous Features vs Continuous Features Correlation Analysis (Pearson Correlation Coefficient)**:

| Feature 1 | Feature 2 | Correlation | Absolute Value |
|-----------|-----------|-------------|----------------|
| Fe | Cr | -0.6566 | 0.6566 |
| Fe | Co | -0.6302 | 0.6302 |
| Cr | TEC2 | -0.2917 | 0.2917 |
| Co | Cr | 0.2639 | 0.2639 |
| Co | TEC2 | -0.1459 | 0.1459 |
| Fe | TEC2 | -0.1022 | 0.1022 |


**Continuous Features vs Continuous Features Correlation Analysis (Spearman's Rank Correlation)**:

| Feature 1 | Feature 2 | Correlation | Absolute Value |
|-----------|-----------|-------------|----------------|
| Fe | Cr | -0.5723 | 0.5723 |
| Fe | Co | -0.4664 | 0.4664 |
| Cr | TEC2 | -0.1575 | 0.1575 |
| Co | TEC2 | -0.1478 | 0.1478 |
| Fe | TEC2 | -0.1266 | 0.1266 |
| Co | Cr | 0.0580 | 0.0580 |


**Categorical Features vs Categorical Features Correlation Analysis (Cramér's V Coefficient)**:

| Feature 1 | Feature 2 | Cramér's V | Absolute Value | Strength |
|-----------|-----------|------------|----------------|----------|
| Ni | V | 0.8580 | 0.8580 | Very Strong |
| Ni | Cu | 0.3333 | 0.3333 | Weak |
| V | Cu | 0.1925 | 0.1925 | Very Weak |


**Continuous Features vs Categorical Features Correlation Analysis (Correlation Ratio)**:

| Categorical Feature | Continuous Feature | Correlation Ratio | Absolute Value | Strength |
|-------------------|-------------------|-------------------|----------------|----------|
| Ni | Co | 0.7430 | 0.7430 | Large effect (Strong association) |
| V | Co | 0.6132 | 0.6132 | Large effect (Strong association) |
| Ni | Fe | 0.3968 | 0.3968 | Large effect (Strong association) |
| V | Fe | 0.3871 | 0.3871 | Large effect (Strong association) |
| Ni | Cr | 0.3662 | 0.3662 | Large effect (Strong association) |
| V | Cr | 0.3453 | 0.3453 | Large effect (Strong association) |
| Ni | TEC2 | 0.1245 | 0.1245 | Medium effect (Moderate association) |
| Cu | TEC2 | 0.0396 | 0.0396 | Small effect (Weak association) |
| V | TEC2 | 0.0251 | 0.0251 | Small effect (Weak association) |
| Cu | Fe | 0.0088 | 0.0088 | Negligible |
| Cu | Cr | 0.0034 | 0.0034 | Negligible |
| Cu | Co | 0.0009 | 0.0009 | Negligible |


**Impact Assessment**: High feature correlation may lead to multicollinearity issues and reduced model interpretability.

#### 2.4.2.2 Multicollinearity Detection

**Methodology**: Variance Inflation Factor (VIF) analysis was conducted using linear regression. VIF values ≥ 5.0 indicate problematic multicollinearity.

**Results**: 
- Average VIF: 1000.000
- Maximum VIF: 1000.000
- Features with VIF ≥ 5.0: 6

**Statistical Findings**:
**VIF Scores for All Features**:

| Feature | VIF Score | R² | Interpretation | Status |
|---------|-----------|----|--------------|---------|
| Ni | 1000.0000 | 0.9990 | Severe | ⚠️ HIGH |
| V | 1000.0000 | 0.9990 | Severe | ⚠️ HIGH |
| Cu | 1000.0000 | 0.9990 | Severe | ⚠️ HIGH |
| Fe | 1000.0000 | 0.9990 | Severe | ⚠️ HIGH |
| Co | 1000.0000 | 0.9990 | Severe | ⚠️ HIGH |
| Cr | 1000.0000 | 0.9990 | Severe | ⚠️ HIGH |


**Methodological Impact**: Elevated VIF scores suggest linear dependencies between predictors, which may compromise model stability and coefficient interpretation.

#### 2.4.2.3 Feature Distribution Analysis

**Methodology**: 
- Continuous features: Shapiro-Wilk test (n≤5000), Jarque-Bera test (n≥50), D'Agostino test (n≥20) for normality
- Skewness assessment using sample skewness coefficient
- Outlier detection via Interquartile Range (IQR) method
- Categorical features: Gini coefficient, entropy, and class imbalance ratio analysis

**Results**: 0 distribution-related issues identified across 7 continuous and 6 categorical features.

**Continuous Features Statistical Summary**:
| Feature | mean | std | min | max | max | median | Skewness | Kurtosis | Normality | Outliers (%) | Issues |
|---------|----------|---------|----------|---------|----------|---------|----------|-----------|-------------|--------|
| Co | 0.524 | 0.110 | 0.175 | 0.692 | 0.692 | 0.542 | -1.528 | 3.441 | No | 20.0% | 3 |
| Cr | 0.079 | 0.045 | 0.000 | 0.133 | 0.133 | 0.100 | -0.919 | -0.576 | No | 0.0% | 0 |
| Fe | 0.337 | 0.057 | 0.210 | 0.465 | 0.465 | 0.333 | 0.167 | 0.518 | Yes | 20.0% | 4 |

**Continuous Feature Distribution Issues:**
- Feature 'Fe' has high outlier ratio (20.0%)
- Feature 'Co' is highly skewed (-1.53)
- Feature 'Co' has high outlier ratio (20.0%)
- Feature 'Co' significantly deviates from normal distribution


**Categorical Features Statistical Summary**:
| Feature | Classes | Gini Coeff | Imbalance Ratio | Entropy | Issues |
|---------|---------|------------|-----------------|---------|--------|
| distribution_statistics | 0 | 0.000 | 1.0:1 | 0.000 | 0 |
| imbalance_analysis | 0 | 0.000 | 1.0:1 | 0.000 | 0 |
| cardinality_analysis | 0 | 0.000 | 1.0:1 | 0.000 | 0 |


**Distribution Quality Impact**: Feature distributions meet statistical assumptions for machine learning applications.

#### 2.4.2.5 Statistical Summary

**Validation Framework Performance**:
- Total validation checks: 10
- Passed checks: 4 (40.0%)
- Failed checks: 6

**Data Quality Confidence**: Based on the comprehensive validation framework, the dataset demonstrates low statistical reliability for machine learning applications.

#### 2.4.3 Data Quality Issues and Impact Assessment

**Critical Issues Identified:**

- Training data has insufficient samples: 20 < 50
- High suspicion data leakage: 'TEC2' (correlation: 1.000)
- High suspicion data leakage: 'TEC2' (correlation: 1.000)
- High suspicion data leakage: 'TEC' (correlation: 1.000)
- High suspicion data leakage: 'TEC' (correlation: 1.000)
- Found 7 high feature correlations (threshold: 0.7)
- Excessive multicollinearity detected - consider feature selection
- Detected 6 features with high VIF (>= 5.0)
- Found 7 highly correlated feature pairs
- Feature 'Fe' has high outlier ratio (20.0%)
- Feature 'Co' is highly skewed (-1.53)
- Feature 'Co' has high outlier ratio (20.0%)

**Data Quality Recommendations:**

1. Ensure feature consistency across train/test/validation datasets
2. Apply balancing techniques (SMOTE, undersampling, class weights)
3. Investigate high correlations and consider feature selection
4. Consider target transformation for heavily skewed targets
5. Address distribution issues through transformation or preprocessing
6. Resolve multicollinearity using VIF-guided feature selection or regularization
7. Address multicollinearity through feature selection or regularization


#### 2.4.4 Academic and Methodological Implications

The data validation results indicate that the dataset does not meet the quality standards required for academic machine learning research. Poor data quality may compromise experimental validity. Significant preprocessing and quality improvements are recommended before publication.

**Reproducibility Impact**: Low reproducibility confidence due to data quality issues. Preprocessing standardization required for reliable replication.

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
          0.4113200215473391,
          0.5006262308640593,
          0.5087350189155417,
          0.17937085341211373,
          0.5016229190371988,
          0.5023647832465764
        ]
      ],
      "kernel_type": "RBFKernel",
      "noise_variance": 0.007435642517896725,
      "mean_constant": 0.33762703768613683,
      "mean_type": "ConstantMean",
      "outcome_means": [
        [
          4.718447854656915e-16
        ]
      ],
      "outcome_stdvs": [
        [
          1.025978352085154
        ]
      ],
      "model_index": 0
    },
    {
      "lengthscales": [
        [
          0.4113200215473391,
          0.5006262308640593,
          0.5087350189155417,
          0.17937085341211373,
          0.5016229190371988,
          0.5023647832465764
        ]
      ],
      "kernel_type": "RBFKernel",
      "noise_variance": 0.007435642517896725,
      "mean_constant": 0.33762703768613683,
      "mean_type": "ConstantMean",
      "outcome_means": [
        [
          4.718447854656915e-16
        ]
      ],
      "outcome_stdvs": [
        [
          1.025978352085154
        ]
      ],
      "model_index": 1
    }
  ],
  "lengthscales_summary": {
    "mean": 0.4340066378371381,
    "std": 0.11875841297163145,
    "min": 0.17937085341211373,
    "max": 0.5087350189155417
  },
  "noise_variances_summary": {
    "mean": 0.007435642517896725,
    "std": 0.0,
    "min": 0.007435642517896725,
    "max": 0.007435642517896725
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
| MAE | 0.641867 ± 0.416347 | 0.351452 | 1.464200 |
| MSE | 0.895419 ± 1.294230 | 0.173463 | 3.477565 |
| R2 | 0.221134 ± 0.840620 | -1.437565 | 0.873759 |
| RMSE | 0.765834 ± 0.555804 | 0.416488 | 1.864823 |



#### Fold-wise Results

#### Detailed Fold-wise Performance

| Fold | MAE | MSE | R2 | RMSE |
|------|---------|---------|---------|---------|
| 1 | 0.400918 | 0.173463 | 0.667798 | 0.416488 |
| 2 | 1.464200 | 3.477565 | -1.437565 | 1.864823 |
| 3 | 0.442690 | 0.211436 | 0.873759 | 0.459822 |
| 4 | 0.351452 | 0.191347 | 0.496817 | 0.437432 |
| 5 | 0.550076 | 0.423285 | 0.504862 | 0.650603 |

#### Statistical Summary

| Metric | Mean | Std Dev | Min | Max | 95% CI |
|--------|------|---------|-----|-----|--------|
| MAE | 0.641867 | 0.416347 | 0.351452 | 1.464200 | [0.276923, 1.006812] |
| MSE | 0.895419 | 1.294230 | 0.173463 | 3.477565 | [-0.239024, 2.029862] |
| R2 | 0.221134 | 0.840620 | -1.437565 | 0.873759 | [-0.515702, 0.957970] |
| RMSE | 0.765834 | 0.555804 | 0.416488 | 1.864823 | [0.278651, 1.253017] |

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
- **Cross-Validation Data**: `trained_models/7bd61203-5f0a-4e3b-bedf-239298ec1368/cross_validation_data/`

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

- **Generation Time**: 2025-09-10 14:48:29
- **Model ID**: `7bd61203-5f0a-4e3b-bedf-239298ec1368`
- **Training System**: Gaussian Process MCP Tool
- **Report Version**: 2.0 (Enhanced for GP)

### A.2 File Structure

```
7bd61203-5f0a-4e3b-bedf-239298ec1368/
├── preprocessing_pipeline.pkl
├── evaluation_metrics.csv
├── processed_data.csv
├── processed_features.csv
├── processed_target.csv
├── raw_data.csv
├── categorical_cramers_v_correlation.png
├── categorical_feature_cardinality.png
├── categorical_feature_distributions.png
├── categorical_vif_details.png
├── continuous_feature_distributions.png
├── continuous_feature_normality.png
├── continuous_feature_outliers.png
├── continuous_feature_violin_plots.png
├── continuous_pearson_correlation.png
├── continuous_spearman_correlation.png
├── encoding_strategy_summary.png
├── feature_target_categorical_association.png
├── feature_target_continuous_correlation.png
├── mixed_correlation_ratio.png
├── vif_scores.png
├── vif_threshold_analysis.png
├── cross_validation_results.json
├── data_validation_report.json
├── gp_model_metadata.json
├── metadata.json
├── preprocessing_info.json
├── training_report.json
├── training_summary.json
├── cross_validation_data/
│   ├── 7bd61203-5f0a-4e3b-bedf-239298ec1368_cv_predictions_original.csv
│   ├── 7bd61203-5f0a-4e3b-bedf-239298ec1368_cv_predictions_processed.csv
│   ├── 7bd61203-5f0a-4e3b-bedf-239298ec1368_cv_scatter_plot.png
│   ├── 7bd61203-5f0a-4e3b-bedf-239298ec1368_original_data.csv
│   ├── 7bd61203-5f0a-4e3b-bedf-239298ec1368_preprocessed_data.csv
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
