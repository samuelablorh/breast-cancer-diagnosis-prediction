# Breast Cancer Diagnosis Prediction

## 1. Project Information

Project Name: Breast Cancer Diagnosis Prediction

Project Type: Supervised Learning / Classification

Date Started: 2026-11-29

Date Completed: 2026-12-16

Author: Samuel Ablordeppey

### Project Description

An end-to-end machine learning project for predicting whether a breast mass is malignant or benign using classification models, Python, scikit-learn, and the Breast Cancer Wisconsin (Diagnostic) dataset.

A machine learning classification project that uses measurements extracted from digitized images of fine needle aspirates (FNA) of breast masses to distinguish between malignant and benign tumors. Includes data cleaning, exploratory data analysis, feature engineering, feature selection, classification model comparison, hyperparameter tuning, and model evaluation.

### Objective

Build and evaluate classification models capable of predicting whether a breast mass is malignant or benign using characteristics such as radius, texture, perimeter, area, smoothness, compactness, concavity, and symmetry.

### Expected Outcome

A trained and evaluated classification model that accepts breast mass measurements and predicts whether the mass is malignant or benign, alongside the corresponding prediction probabilities.

## 2. Problem Definition

### Real-World Problem

Breast cancer diagnosis involves determining whether a breast mass is malignant or benign. Accurate classification can support medical professionals in assessing diagnostic findings and making informed clinical decisions.

### Machine Learning Problem

Use labeled breast mass measurements to learn the relationship between tumor characteristics and their corresponding diagnoses, then use the learned relationship to classify unseen observations as malignant or benign.

### Problem Type

- Supervised Learning
- Binary Classification

### Target Variable

Name: `diagnosis`

Type: Categorical (Binary)

Description: Indicates whether the breast mass is malignant or benign.

Values:

- `M`: Malignant (cancerous)
- `B`: Benign (non-cancerous)

### Features

The input features are listed in the Data Dictionary section below.

## 3. Requirements & Constraints

### Functional Requirements

1. Load the Breast Cancer Wisconsin (Diagnostic) dataset.
2. Inspect the dataset structure, data types, and data quality.
3. Clean and preprocess the data.
4. Perform exploratory data analysis (EDA).
5. Investigate missing values, duplicate records, and potential data-quality issues.
6. Analyze the distribution of the target variable.
7. Investigate relationships between tumor measurements and diagnosis.
8. Perform feature selection and feature engineering where appropriate.
9. Split the dataset into training and testing sets using stratification.
10. Train classification models.
11. Evaluate model performance using appropriate classification metrics.
12. Compare classification algorithms.
13. Tune promising models using cross-validation and hyperparameter optimization.
14. Analyze confusion matrices and classification errors.
15. Interpret feature importance and model predictions.
16. Save the selected trained model and preprocessing pipeline.
17. Generate predictions and class probabilities for new observations.

### Technical Requirements

1. Python
2. Pandas
3. NumPy
4. Scikit-learn
5. Matplotlib
6. Seaborn
7. Joblib
8. XGBoost, LightGBM, or CatBoost, where appropriate

### Constraints

- The dataset contains 569 observations and 32 meaningful columns: one identifier, one target variable, and 30 numerical features. The commonly distributed CSV also contains an additional empty column named `Unnamed: 32`.
- The target variable, `diagnosis`, contains two classes: Malignant (`M`) and Benign (`B`).
- The dataset contains 212 malignant observations and 357 benign observations, resulting in moderate class imbalance.
- The dataset contains numerical features representing measurements of breast mass characteristics.
- The 30 predictor features are derived from 10 tumor characteristics, each represented by mean, standard error, and worst values.
- The `id` column is an identifier and should not automatically be treated as a predictive feature.
- The `Unnamed: 32` column is empty and should be investigated and removed during data cleaning.
- Numerical features have different measurement scales, requiring appropriate scaling for scale-sensitive algorithms.
- Several features may be highly correlated, requiring investigation of multicollinearity and feature redundancy.
- Feature selection may be useful because some measurements provide overlapping information.
- Class imbalance must be considered when selecting evaluation metrics and decision thresholds.
- False negatives are particularly important because incorrectly classifying a malignant tumor as benign can have serious consequences.
- Model performance depends on data quality, feature relevance, preprocessing, and the evaluation strategy.
- The dataset represents a specific diagnostic dataset and may not generalize to different populations, clinical settings, or imaging procedures.
- The dataset is intended for machine learning education and experimentation, not real-world clinical diagnosis.
- Data leakage must be prevented during preprocessing, feature selection, feature engineering, hyperparameter tuning, and model evaluation.
- Model evaluation should prioritize reliable generalization rather than training performance alone.

## 4. Dataset

### Dataset Information

Dataset Name: Breast Cancer Wisconsin (Diagnostic) Dataset

Project Dataset Name: `breast_cancer_diagnosis.csv`

Source: Kaggle

Dataset URL: [https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

Original Source: UCI Machine Learning Repository

Version: Dataset version available from the linked source at download time

Number of Rows: 569

Number of Columns: 33 in the commonly distributed CSV, including the identifier, target, 30 features, and one empty column.

Number of Predictor Features: 30

File Format: CSV

### Dataset Files

```
data/
 ├── raw/
 │    └── breast_cancer_diagnosis.csv
 ├── external/
 └── processed/
```

- `raw/`: Original downloaded dataset, preserved without modifications.
- `external/`: Additional datasets, if required for supplementary analysis.
- `processed/`: Cleaned or transformed datasets generated during preprocessing.

### Data Dictionary

The dataset contains 10 fundamental tumor characteristics, each represented by three measurements: mean, standard error (`se`), and worst.

| #  | Feature                   | Type        | Description                                              | Role       |
| -- | ------------------------- | ----------- | -------------------------------------------------------- | ---------- |
| 1  | `id`                      | Identifier  | Unique identification number for each observation        | Identifier |
| 2  | `diagnosis`               | Categorical | Diagnosis of the breast mass (M or B)                    | Target     |
| 3  | `radius_mean`             | Numerical   | Mean distance from the center to points on the perimeter | Feature    |
| 4  | `texture_mean`            | Numerical   | Mean variation in gray-scale intensity                   | Feature    |
| 5  | `perimeter_mean`          | Numerical   | Mean perimeter of the tumor                              | Feature    |
| 6  | `area_mean`               | Numerical   | Mean tumor area                                          | Feature    |
| 7  | `smoothness_mean`         | Numerical   | Mean local variation in radius lengths                   | Feature    |
| 8  | `compactness_mean`        | Numerical   | Mean compactness, calculated using perimeter and area    | Feature    |
| 9  | `concavity_mean`          | Numerical   | Mean severity of concave portions of the contour         | Feature    |
| 10 | `concave points_mean`     | Numerical   | Mean number of concave portions of the contour           | Feature    |
| 11 | `symmetry_mean`           | Numerical   | Mean symmetry of the tumor                               | Feature    |
| 12 | `fractal_dimension_mean`  | Numerical   | Mean coastline approximation of the tumor boundary       | Feature    |
| 13 | `radius_se`               | Numerical   | Standard error of radius measurements                    | Feature    |
| 14 | `texture_se`              | Numerical   | Standard error of texture measurements                   | Feature    |
| 15 | `perimeter_se`            | Numerical   | Standard error of perimeter measurements                 | Feature    |
| 16 | `area_se`                 | Numerical   | Standard error of area measurements                      | Feature    |
| 17 | `smoothness_se`           | Numerical   | Standard error of smoothness measurements                | Feature    |
| 18 | `compactness_se`          | Numerical   | Standard error of compactness measurements               | Feature    |
| 19 | `concavity_se`            | Numerical   | Standard error of concavity measurements                 | Feature    |
| 20 | `concave points_se`       | Numerical   | Standard error of concave points measurements            | Feature    |
| 21 | `symmetry_se`             | Numerical   | Standard error of symmetry measurements                  | Feature    |
| 22 | `fractal_dimension_se`    | Numerical   | Standard error of fractal dimension measurements         | Feature    |
| 23 | `radius_worst`            | Numerical   | Largest or worst radius measurement                      | Feature    |
| 24 | `texture_worst`           | Numerical   | Largest or worst texture measurement                     | Feature    |
| 25 | `perimeter_worst`         | Numerical   | Largest or worst perimeter measurement                   | Feature    |
| 26 | `area_worst`              | Numerical   | Largest or worst area measurement                        | Feature    |
| 27 | `smoothness_worst`        | Numerical   | Largest or worst smoothness measurement                  | Feature    |
| 28 | `compactness_worst`       | Numerical   | Largest or worst compactness measurement                 | Feature    |
| 29 | `concavity_worst`         | Numerical   | Largest or worst concavity measurement                   | Feature    |
| 30 | `concave points_worst`    | Numerical   | Largest or worst concave points measurement              | Feature    |
| 31 | `symmetry_worst`          | Numerical   | Largest or worst symmetry measurement                    | Feature    |
| 32 | `fractal_dimension_worst` | Numerical   | Largest or worst fractal dimension measurement           | Feature    |


### Feature and Target Summary

Input Features (X):

```
[    "radius_mean",    "texture_mean",    "perimeter_mean",    "area_mean",    "smoothness_mean",    "compactness_mean",    "concavity_mean",    "concave points_mean",    "symmetry_mean",    "fractal_dimension_mean",    "radius_se",    "texture_se",    "perimeter_se",    "area_se",    "smoothness_se",    "compactness_se",    "concavity_se",    "concave points_se",    "symmetry_se",    "fractal_dimension_se",    "radius_worst",    "texture_worst",    "perimeter_worst",    "area_worst",    "smoothness_worst",    "compactness_worst",    "concavity_worst",    "concave points_worst",    "symmetry_worst",    "fractal_dimension_worst"]
```

Target Variable (y):

```
"diagnosis"
```

### Initial Modeling Considerations

- **Numerical features:** All 30 predictor features are numerical.
- **Categorical target:** `diagnosis`, containing `M` (Malignant) and `B` (Benign).
- **Identifier:** Exclude `id` from model training unless there is a justified reason to investigate it.
- **Data cleaning:** Remove the empty `Unnamed: 32` column and investigate missing values and duplicate records.
- **Feature engineering:** Investigate useful combinations, transformations, and derived features where appropriate.
- **Feature selection:** Investigate feature importance, correlation, multicollinearity, and redundant predictors.
- **Feature scaling:** Standardization is useful for scale-sensitive models such as Logistic Regression, KNN, SVM, and regularized linear models. Tree-based models generally do not require scaling.
- **Categorical encoding:** Encode `diagnosis` into binary numerical labels, for example, `M = 1` and `B = 0`.
- **Initial classification model:** Logistic Regression.
- **Candidate models:** Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost, LDA, and Naive Bayes.
- **Evaluation metrics:** Accuracy, Precision, Recall, F1-score, Specificity, ROC-AUC, and PR-AUC.
- **Confusion matrix:** Analyze True Positives, True Negatives, False Positives, and False Negatives.
- **Validation strategy:** Stratified train-test split and stratified cross-validation, with preprocessing fitted within a scikit-learn pipeline to prevent data leakage.
- **Class imbalance:** Consider class weights and other imbalance-handling techniques where appropriate.
- **Decision threshold:** Investigate whether the default 0.5 classification threshold is appropriate, particularly when evaluating the cost of false negatives.
- **Model interpretation:** Analyze feature importance, coefficients, and the relationship between tumor measurements and predicted diagnoses.

The aim is to compare a simple baseline with more advanced classification models and select a model based on reliable validation and test-set performance, with particular attention to recall for malignant cases and the balance between sensitivity and specificity.

### Data Split

**Training:** 80%

**Validation:** Used during model development

**Testing:** 20%

## 5. Environment & Dependencies

Operating System: Windows 11

Python Version: 3.12

Main Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib

### Virtual Environment Configuration

Environment Tool: `venv`

Environment Directory: `.venv/`

Create Environment:

```
python -m venv .venv
```

Activate Environment (Windows PowerShell):

```
.\.venv\Scripts\Activate.ps1
```

Deactivate Environment:

```
deactivate
```

Upgrade pip:

```
python -m pip install --upgrade pip
```

### Installation

Activate virtual environment above then

```
python -m pip install -r requirements.txt
```

### Reproducibility

Random Seed: 42

Environment: Python virtual environment (`.venv`)

Dependency Management: `requirements.txt`

Development Dataset Version: Version 0.1.0

## 6. Data Understanding

### Initial Inspection

The dataset was inspected for:

- Number of observations
- Number of features
- Data types
- Missing values
- Duplicate records
- Unique values
- Numerical distributions
- Categorical variables
- Target distribution

### Initial Observations

1. The dataset contains both numerical and categorical features.
2. No features contain missing values.
3. One duplicate row was identified.
4. Some features show low multicollinearity.

## 7. Data Cleaning

### Missing Values

**Problem:** No columns contain missing values.

**Detection:** Pandas isnull() analysis.

**Treatment:** Numerical variables were imputed using appropriate statistical values, while categorical variables were handled according to their meaning and missing-value behavior.

**Reason:** The model requires a complete numerical feature matrix.

### Duplicates

**Detected:** No significant duplicate observations were identified.

**Action:** Dataset was checked before modeling.

**Reason:** Duplicate observations can distort model training.

### Invalid Values

**Problem:** Some variables contained values requiring interpretation before modeling.

**Action:** Values were inspected and corrected or transformed where necessary.

**Reason:** Invalid values can introduce incorrect relationships into the model.

### Outliers

**Detection:** Statistical analysis and visualization.

**Treatment:** Investigated individually rather than automatically removing all outliers.

**Reason:** Extreme values may represent legitimate observations in the dataset.

### Data Leakage

**Potential leakage:** Features that directly reveal the target or information unavailable at prediction time.

**Detection:** Feature review and train/test preprocessing separation.

**Action:** Leakage-prone information was excluded.

## 8. Exploratory Data Analysis

### Univariate Analysis
The distributions of numerical variables were examined using histograms and descriptive statistics.

### Bivariate Analysis
Relationships between individual features and the target feature were examined using scatter plots, box plots, and correlation analysis.

### Multivariate Analysis
Feature relationships and correlations were examined to identify:

- Strong predictors
- Redundant features
- Multicollinearity
- Potential interactions

### Important Findings

1. Some features have a stronger relationship with the target variable than others.
2. Several numerical features are weakly correlated with one another.
3. The target distribution may exhibit skewness due to extreme values.

## 9. Feature Engineering


### Features Created

| Feature | Method / Formula | Reason |
| ------- | ---------------- | ------ |
|         |                  |        |

### Features Removed

| Feature | Reason |
| ------- | ------ |
|         |        |

### Numerical Transformation
- No Log transformation
- No Power transformation
- No Polynomial transformation

### Categorical Transformation
- One-Hot Encoding

### Scaling

**Method:** `StandardScaler`

**Reason:** Scale numerical features to comparable ranges and support preprocessing consistency.

### Feature Selection

**Methods Used**

- Correlation analysis
- Multicollinearity analysis
- RFECV
- Model-based selection


### Selected Features

```text

````

### Removed Features

```

```


## 10. Assumptions

### Data Assumptions

1. The available dataset is sufficiently representative of the population or observations for which predictions will be made.
2. Historical relationships between input features and the target variable provide useful information for predicting unseen observations.
3. Feature values are measured consistently and accurately.
4. The selected features contain sufficient information to support the intended prediction task.
5. The training and testing data follow reasonably consistent distributions, unless distribution changes are explicitly considered.

### Model Assumptions

1. The assumptions of each selected algorithm are considered during model selection and evaluation.
2. Relationships between input features and the target variable are adequately captured by the selected model.
3. Input features do not contain severe data-quality issues that could compromise model performance.
4. Potential multicollinearity, feature redundancy, and other relevant statistical issues are investigated where applicable.
5. Model predictions are expected to generalize to unseen observations from a reasonably similar data distribution.
6. Model performance is assessed using evaluation metrics appropriate to the problem type and project objectives.

## 11. Baseline Model

**Baseline:** Logistic Regression using the initial processed features.

### Purpose

Establish a reference performance level before applying additional feature engineering, feature selection, and hyperparameter tuning.

### Results

| Accuracy | Precision | Recall   | F1-Score | Specificity | ROC-AUC  | PR-AUC   | CV Mean Recall | CV Recall Std |
| -------- | --------- | -------- | -------- | ----------- | -------- | -------- | -------------- | ------------- |
| 0.964912 | 0.975000  | 0.928571 | 0.951220 | 0.986111    | 0.957341 | 0.931673 | 0.947059       | 0.043226      |

## 12. Model Selection

### Candidate Models

| Model | Reason for Testing |
|---|---|
| Logistic Regression | Establish an interpretable classification baseline |
| Ridge Classifier | Investigate L2 regularization for classification |
| Linear Discriminant Analysis (LDA) | Test classification using class distributions and linear decision boundaries |
| Quadratic Discriminant Analysis (QDA) | Test nonlinear decision boundaries using class-specific covariance |
| Decision Tree Classifier | Capture nonlinear relationships and feature interactions |
| Random Forest Classifier | Improve generalization using an ensemble of decision trees |
| Extra Trees Classifier | Test randomized tree ensembles |
| Gradient Boosting Classifier | Improve classification performance through sequential boosting |
| XGBoost Classifier | Test optimized gradient boosting with regularization |
| LightGBM Classifier | Test efficient gradient boosting |
| CatBoost Classifier | Test gradient boosting with built-in categorical feature support |
| K-Nearest Neighbors (KNN) Classifier | Classify observations based on similarities |
| Support Vector Classifier (SVC) | Model linear and nonlinear decision boundaries using kernels |
| Gaussian Naive Bayes | Test probabilistic classification based on feature distributions |

### Model Selection Criteria

- Predictive performance
- Generalization to unseen observations
- Recall and other relevant classification metrics
- Consistency across cross-validation folds
- Interpretability
- Computational cost
- Model assumptions and suitability for the dataset

## 13. Model Training

**Models:** Classification algorithms defined in the model configuration.

**Features:** Selected original features and any engineered features included in the modeling pipeline.

**Training Data:** Training dataset.

**Preprocessing:** Missing-value handling, feature scaling, categorical encoding, and other required transformations within a scikit-learn pipeline.

**Hyperparameter Tuning:** Cross-validation with model-specific parameter grids.

**Random State:** 42.

### Training Process

1. Split the data into training and testing sets.
2. Fit preprocessing transformations using training data.
3. Apply fitted transformations to the relevant data.
4. Train the classification models.
5. Generate class predictions and probabilities where supported.
6. Evaluate model performance using appropriate classification metrics.
7. Compare models using cross-validation and evaluation results.

## 14. Hyperparameter Tuning

**Method:** Grid search with cross-validation.

**Cross-Validation:** 5-fold stratified cross-validation.

### Parameters Tested

Model-specific hyperparameters defined in the classification model configuration, including regularization strength, tree parameters, learning rates, class weights, kernel settings, and other algorithm-specific parameters where applicable.

### Best Parameters

The best hyperparameters for each model were selected based on cross-validation performance using the configured primary evaluation metric.

Models without a parameter grid retained their default configurations.


## 15. Experiment Tracking

| Experiment | Model | Features | Best Parameters | Metric | Tuned CV Recall | Tuned CV Recall Std | Notes |
|---:|---|---|---|---|---:|---:|---|
| 1 | Support Vector Machine | Selected | `C=10.0`, `class_weight=None`, `kernel='rbf'` | Tuned CV Recall | 0.964706 | 0.028818 | Highest tuned CV Recall |
| 2 | Logistic Regression | Selected | `C=1.0`, `class_weight='balanced'` | Tuned CV Recall | 0.958824 | 0.029994 | Strong classification performance |
| 3 | Gradient Boosting | Selected | `learning_rate=0.1`, `max_depth=2`, `n_estimators=200` | Tuned CV Recall | 0.958824 | 0.014409 | Consistent cross-validation performance |
| 4 | XGBoost | Selected | Tuned parameters | Tuned CV Recall | 0.958824 | 0.014409 | Strong cross-validation performance |
| 5 | Random Forest | Selected | Tuned parameters | Tuned CV Recall | 0.958824 | 0.029994 | Ensemble-based classification |
| 6 | CatBoost | Selected | `depth=6`, `iterations=100`, `learning_rate=0.1` | Tuned CV Recall | 0.952941 | 0.023529 | Gradient boosting classification |
| 7 | Extra Trees | Selected | Tuned parameters | Tuned CV Recall | 0.952941 | 0.029994 | Randomized tree ensemble |
| 8 | LightGBM | Selected | Tuned parameters | Tuned CV Recall | 0.947059 | 0.043226 | Gradient boosting classification |
| 9 | K-Nearest Neighbors | Selected | `n_neighbors=3`, `p=1`, `weights='uniform'` | Tuned CV Recall | 0.947059 | 0.034300 | Similarity-based classification |
| 10 | Decision Tree | Selected | Tuned parameters | Tuned CV Recall | 0.935294 | 0.039019 | Tree-based classification |
| 11 | Quadratic Discriminant Analysis | Selected | `reg_param=0.7` | Tuned CV Recall | 0.935294 | 0.043226 | Quadratic decision boundaries |
| 12 | Ridge Classifier | Selected | `alpha=0.1`, `class_weight='balanced'` | Tuned CV Recall | 0.923529 | 0.060563 | Regularized linear classification |
| 13 | Naive Bayes | Selected | `var_smoothing=1e-11` | Tuned CV Recall | 0.911765 | 0.049215 | Probabilistic classification |
| 14 | Linear Discriminant Analysis | Selected | `shrinkage='auto'` | Tuned CV Recall | 0.894118 | 0.051281 | Linear classification |

### Experiment Notes

- All models were evaluated using the same training and testing split and 5-fold stratified cross-validation.
- Hyperparameters were optimized using model-specific parameter grids.
- Model performance was compared using the configured primary evaluation metric.
- Support Vector Machine achieved the highest tuned cross-validation Recall of **0.964706**.
- Cross-validation standard deviation was considered when assessing the consistency of model performance.
- Final model selection should consider cross-validation performance and variability, with test-set metrics used for independent final evaluation..

---

## 16. Model Evaluation & Consolidated Classification Model Comparison

### Baseline Model Results: Logistic Regression

| Accuracy | Precision | Recall | F1-Score | Specificity | ROC-AUC | PR-AUC | CV Mean Recall | CV Recall Std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.964912 | 0.975000 | 0.928571 | 0.951220 | 0.986111 | 0.957341 | 0.931673 | 0.947059 | 0.043226 |

### Consolidated Classification Model Comparison

| Model | Initial CV Recall | Initial CV Recall Std | Initial Test Accuracy | Initial Test Precision | Initial Test Recall | Initial Test F1 | Initial Test Specificity | Initial Test ROC-AUC | Initial Test PR-AUC | Tuned CV Recall | Tuned CV Recall Std | Tuned Test Accuracy | Tuned Test Precision | Tuned Test Recall | Tuned Test F1 | Tuned Test Specificity | Tuned Test ROC-AUC | Tuned Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Support Vector Machine | 0.947059 | 0.034300 | 0.973684 | 1.000000 | 0.928571 | 0.962963 | 1.000000 | 0.964286 | 0.954887 | 0.964706 | 0.028818 | 0.973684 | 1.000000 | 0.928571 | 0.962963 | 1.000000 | 0.964286 | 0.954887 |
| Gradient Boosting | 0.947059 | 0.034300 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 | 0.958824 | 0.014409 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 |
| XGBoost | 0.947059 | 0.028818 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 | 0.958824 | 0.014409 | 0.973684 | 1.000000 | 0.928571 | 0.962963 | 1.000000 | 0.964286 | 0.954887 |
| Random Forest | 0.941176 | 0.041595 | 0.973684 | 1.000000 | 0.928571 | 0.962963 | 1.000000 | 0.964286 | 0.954887 | 0.958824 | 0.029994 | 0.964912 | 0.975000 | 0.928571 | 0.951220 | 0.986111 | 0.957341 | 0.931673 |
| Logistic Regression | 0.952941 | 0.039896 | 0.964912 | 0.975000 | 0.928571 | 0.951220 | 0.986111 | 0.957341 | 0.931673 | 0.958824 | 0.029994 | 0.973684 | 0.975610 | 0.952381 | 0.963855 | 0.986111 | 0.969246 | 0.946696 |
| CatBoost | 0.952941 | 0.023529 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 | 0.952941 | 0.023529 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 |
| Extra Trees | 0.941176 | 0.037203 | 0.973684 | 1.000000 | 0.928571 | 0.962963 | 1.000000 | 0.964286 | 0.954887 | 0.952941 | 0.029994 | 0.964912 | 0.975000 | 0.928571 | 0.951220 | 0.986111 | 0.957341 | 0.931673 |
| K-Nearest Neighbors | 0.917647 | 0.034300 | 0.956140 | 0.974359 | 0.904762 | 0.938272 | 0.986111 | 0.945437 | 0.916651 | 0.947059 | 0.034300 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 |
| LightGBM | 0.947059 | 0.043226 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 | 0.947059 | 0.043226 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 |
| Decision Tree | 0.894118 | 0.060563 | 0.929825 | 0.904762 | 0.904762 | 0.904762 | 0.944444 | 0.924603 | 0.853682 | 0.935294 | 0.039019 | 0.912281 | 0.880952 | 0.880952 | 0.880952 | 0.930556 | 0.905754 | 0.819937 |
| Quadratic Discriminant Analysis | 0.929412 | 0.044019 | 0.938596 | 0.972973 | 0.857143 | 0.911392 | 0.986111 | 0.921627 | 0.886608 | 0.935294 | 0.043226 | 0.938596 | 0.972973 | 0.857143 | 0.911392 | 0.986111 | 0.921627 | 0.886608 |
| Ridge Classifier | 0.894118 | 0.054551 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 | 0.923529 | 0.060563 | 0.982456 | 1.000000 | 0.952381 | 0.975610 | 1.000000 | 0.976190 | 0.969925 |
| Naive Bayes | 0.911765 | 0.049215 | 0.921053 | 0.923077 | 0.857143 | 0.888889 | 0.958333 | 0.907738 | 0.843840 | 0.911765 | 0.049215 | 0.921053 | 0.923077 | 0.857143 | 0.888889 | 0.958333 | 0.907738 | 0.843840 |
| Linear Discriminant Analysis | 0.888235 | 0.059988 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 | 0.894118 | 0.051281 | 0.964912 | 1.000000 | 0.904762 | 0.950000 | 1.000000 | 0.952381 | 0.939850 |

### Best Parameters

The best parameters for each model are recorded in the consolidated model comparison results and experiment tracking section.

### Evaluation Summary

- **Best initial CV Recall:** Logistic Regression and CatBoost, both achieving 0.952941.
- **Best tuned CV Recall:** Support Vector Machine, achieving 0.964706.
- **Best tuned CV Recall consistency:** Gradient Boosting and XGBoost, both recording a standard deviation of 0.014409.
- **Best tuned test Accuracy:** Ridge Classifier, achieving 0.982456.
- **Best tuned test Precision:** Several models achieved 1.000000.
- **Best tuned test Recall:** Logistic Regression and Ridge Classifier, both achieving 0.952381.
- **Best tuned test F1-Score:** Ridge Classifier, achieving 0.975610.
- **Best tuned test Specificity:** Several models achieved 1.000000.
- **Best tuned test ROC-AUC:** Ridge Classifier, achieving 0.976190.
- **Best tuned test PR-AUC:** Ridge Classifier, achieving 0.969925.
- **Baseline:** Logistic Regression achieved a test Recall of 0.928571 and test Accuracy of 0.964912.
- **Effect of tuning:** Model performance varied across evaluation metrics. Some models improved their cross-validation or test results, while others showed little change or decreased performance.
- **Model selection:** Support Vector Machine achieved the highest tuned CV Recall. Ridge Classifier achieved the strongest test-set results across several metrics. Final selection should consider cross-validation performance, consistency, and independent test-set evaluation rather than relying on a single metric.

**Output file:** `outputs/tables/final_model-models_comparison.csv`

## 17. Error Analysis

### Major Errors

1. Evaluate classification errors using the confusion matrix, classification report, and relevant classification metrics.
2. False negatives occur when malignant cases are incorrectly predicted as benign.
3. False positives occur when benign cases are incorrectly predicted as malignant.
4. Examine misclassified observations to identify patterns and potential weaknesses in the model.

### Possible Causes

1. Overlapping feature patterns between benign and malignant cases.
2. Limited or insufficiently informative features.
3. Nonlinear relationships and feature interactions not adequately captured by the model.
4. Outliers or unusual observations.
5. Class imbalance or differences between training and test data distributions.

### Improvements

1. Investigate false negatives and false positives separately.
2. Prioritize reducing false negatives because malignant cases are the positive class.
3. Evaluate alternative classification thresholds where probability predictions are available.
4. Improve feature engineering and investigate useful feature interactions.
5. Compare models using stratified cross-validation and appropriate classification metrics.
6. Investigate whether feature selection, class weighting, or alternative models improve performance.

## 18. Model Interpretation

### Feature Importance

Permutation importance was used to evaluate how shuffling individual input features affected the selected model's predictive performance.

### Explainability

**Methods:** Permutation importance and model-specific interpretation methods, where applicable.

### Key Findings

1. Feature importance helps identify features that contribute most to predictive performance.
2. Permutation importance measures the change in model performance when a feature is shuffled.
3. Features with low or negative permutation importance may provide limited useful predictive information.
4. Correlated features can influence the interpretation of individual feature importance scores.
5. Feature importance indicates predictive contribution, not necessarily causation.

**Note:** Confirm the leading features using the final model's feature importance results before reporting specific findings.

## 19. Bias & Data Quality

### Potential Bias

The dataset may not fully represent all populations, demographic groups, clinical settings, or future observations. Consequently, model performance may not generalize to populations or settings that differ from the dataset.

### Data Quality Issues

1. Missing values, where present, requiring appropriate treatment.
2. Numerical features with different scales.
3. Potential outliers and unusual observations.
4. Duplicate records or inconsistent values, where present.
5. Potentially correlated or redundant features.
6. Potential differences between training data and future prediction data.

### Impact

These issues can affect model performance, interpretation, and generalization. The preprocessing pipeline helps handle missing values, feature scaling, and categorical encoding where required. However, preprocessing cannot eliminate dataset bias or guarantee accurate predictions on data outside the original distribution.

## 20. Final Model

**Model:** Support Vector Machine (SVM) Classifier  
**Version:** 1.0  
**Selection Criterion:** Highest tuned cross-validation Recall, with lower cross-validation Recall standard deviation used as a secondary criterion.  
**Features:** Selected original and engineered features included in the final modeling pipeline.

### Final Configuration

```text
Model: Support Vector Classifier (SVC)
Kernel: RBF
Hyperparameters:
    C: 10.0
    class_weight: None
    kernel: rbf
Preprocessing: Scikit-learn Pipeline
Features: Selected original and engineered features
Cross-Validation: 5-fold Stratified Cross-Validation
Random State: 42
Positive Class: Malignant (1)
Primary Metric: Recall
```

### Final Performance

| Metric | Initial Model | Tuned Model |
|---|---:|---:|
| Cross-Validation Recall | 0.947059 | 0.964706 |
| Cross-Validation Recall Std | 0.034300 | 0.028818 |
| Test Accuracy | 0.973684 | 0.973684 |
| Test Precision | 1.000000 | 1.000000 |
| Test Recall | 0.928571 | 0.928571 |
| Test F1 | 0.962963 | 0.962963 |
| Test Specificity | 1.000000 | 1.000000 |
| Test ROC-AUC | 0.964286 | 0.964286 |
| Test PR-AUC | 0.954887 | 0.954887 |

**Validation Note:** The Support Vector Machine was selected because it achieved the highest tuned cross-validation Recall of **0.964706** among the candidate models. Its cross-validation Recall standard deviation was **0.028818**, indicating relatively consistent performance across the five folds.

Tuning improved cross-validation Recall from **0.947059** to **0.964706** and reduced its standard deviation from **0.034300** to **0.028818**. However, the initial and tuned models produced identical test-set metrics. The tuned model achieved a test Recall of **0.928571**, meaning it correctly identified approximately **92.86%** of malignant cases in the test set.

### Feature Importance

Permutation importance was used to evaluate how shuffling individual input features affected the selected model's predictive performance. Higher values indicate a greater deterioration in model performance after shuffling.

| Rank | Feature | Importance | Importance Std |
|---|---|---:|---:|
| 1 | To be confirmed | Not available | Not available |
| 2 | To be confirmed | Not available | Not available |
| 3 | To be confirmed | Not available | Not available |

**Feature Importance Note:** Insert the actual leading features and their values from the final model's permutation importance results before drawing conclusions. If permutation importance is calculated using the complete pipeline and original test features, the results represent original input features rather than individual transformed or engineered features.

### Final Validation Summary

The tuned Support Vector Machine was selected based on its highest cross-validation Recall of **0.964706** and cross-validation Recall standard deviation of **0.028818**. On the held-out test set, it achieved:

- **Accuracy:** 0.973684
- **Precision:** 1.000000
- **Recall:** 0.928571
- **F1:** 0.962963
- **Specificity:** 1.000000
- **ROC-AUC:** 0.964286
- **PR-AUC:** 0.954887

The model correctly identified the malignant cases in the test set with a Recall of approximately **92.86%** and produced no false positives. However, its test Recall indicates that some malignant cases were missed.

These results apply to the test data used in this project. Performance on new data may differ. The model is intended for educational and predictive modeling purposes, not clinical diagnosis or medical decision-making.


## 21. Model Persistence

**Method:** Joblib

```text
models/
 └── best_classification_model.joblib
```

### Required Preprocessing

The saved pipeline contains the fitted preprocessing steps required to transform incoming data before generating predictions. This includes the applicable missing-value imputation, feature scaling, categorical encoding, and feature engineering transformations.

The saved model includes the tuned Support Vector Classifier and its selected hyperparameters.

## 22. Prediction / Inference

### Input Requirements

The final Support Vector Classifier requires the same raw input features used during model training. The fitted preprocessing pipeline handles the required transformations before generating predictions.

**Expected Input Features**

```text
radius_mean
texture_mean
perimeter_mean
area_mean
smoothness_mean
compactness_mean
concavity_mean
concave points_mean
symmetry_mean
fractal_dimension_mean
radius_se
texture_se
perimeter_se
area_se
smoothness_se
compactness_se
concavity_se
concave points_se
symmetry_se
fractal_dimension_se
radius_worst
texture_worst
perimeter_worst
area_worst
smoothness_worst
compactness_worst
concavity_worst
concave points_worst
symmetry_worst
fractal_dimension_worst
```

**Target Column:** `diagnosis`

**Original Target Labels:**
- `B`: Benign
- `M`: Malignant

**Encoded Target Labels:**
- `0`: Benign
- `1`: Malignant

Important: Supply the original 30 predictor columns expected by the trained pipeline. Do not include `id`, `diagnosis`, or `Unnamed: 32` as input features. Do not manually scale, encode, or engineer features if these transformations are already included in the pipeline. Missing values should be handled according to the fitted preprocessing configuration.

### Prediction Output

The model can generate:

1. **Predicted Class:** `0` (Benign) or `1` (Malignant).
2. **Predicted Label:** Benign or Malignant.
3. **Prediction Probability:** Class probabilities, if probability estimation is enabled in the fitted SVC.

The predicted class represents the model's classification, not a confirmed medical diagnosis.

## 23. Deployment (Future)

**Deployment Type:** Local application / API / Web application

**Technology:** FastAPI or Streamlit

### Deployment Structure

```text
deployment/
 ├── api/
 ├── app/
 └── config/
```

## 24. Testing (Future)

### Tests

- Data validation
- Preprocessing
- Model prediction
- Missing input handling
- Invalid input handling
- Edge cases
- Prediction output

### Results

**Tests Passed:** N/A

**Tests Failed:** N/A

## 25. Problems & Solutions

| Problem | Cause | Solution |
|---|---|---|
| Missing values | Incomplete observations | Appropriate imputation or removal where justified |
| Categorical features | Non-numerical values | Suitable categorical encoding |
| Multicollinearity | Correlated predictors | Feature analysis and regularization where appropriate |
| Skewed variables | Asymmetric distributions | Transformation where appropriate |
| Large residuals | Difficult-to-predict observations | Residual analysis and error investigation |
| Model overfitting | Excessive model complexity or sensitivity to training data | Cross-validation, regularization, and hyperparameter tuning |
| Inconsistent model performance | Differences between validation and test results | Compare cross-validation and test metrics |
| Data leakage | Information from validation or test data influencing training | Use appropriate data splitting and pipelines |
| Model reproducibility | Different settings or preprocessing between runs | Fixed random seeds, consistent pipelines, and saved model artifacts |
| Poor generalization | Differences between training data and real-world data | Evaluate on representative, unseen data |

## 26. Lessons Learned

### Machine Learning

1. Data quality and preprocessing influence classification model performance.
2. Stratified cross-validation provides a more reliable basis for model selection by preserving class proportions across folds.
3. Hyperparameter tuning can improve cross-validation performance without improving every test metric.
4. Recall is particularly important when identifying malignant cases because false negatives can have serious consequences.
5. Precision, F1, Specificity, ROC-AUC, and PR-AUC provide additional perspectives on classification performance.
6. Feature importance helps identify influential predictors but does not establish causation.
7. Different classification algorithms perform differently on the same dataset.
8. Evaluation metrics should be selected according to the classification problem and project objectives.

### Technical

1. Scikit-learn pipelines help keep preprocessing consistent during training and prediction.
2. Preprocessing and feature selection must be fitted without leaking information from validation or test data.
3. Saving the fitted pipeline allows predictions to be generated without retraining.
4. Permutation importance helps assess how individual input features contribute to predictive performance.
5. Consistent evaluation procedures make model comparisons more meaningful.
6. Probability estimation enables threshold adjustment and additional evaluation where supported by the selected classifier.

### Project Development

1. Documentation makes experiments, results, and decisions easier to track.
2. Separating data, source code, models, and outputs improves project organization.
3. Reproducibility should be considered from the beginning.
4. Comparing initial and tuned models helps explain the effects of hyperparameter tuning.
5. Recording model configurations and evaluation metrics supports future improvements.

## 27. Limitations

1. Model performance depends on the quality, completeness, and representativeness of the dataset.
2. The dataset may not adequately represent all populations, demographic groups, or clinical settings.
3. The selected model may not generalize equally well to different populations or data distributions.
4. Hyperparameter tuning does not guarantee improvements across every evaluation metric.
5. Test results may not fully represent performance on future, unseen data.
6. Correlated features can affect the interpretation of permutation importance.
7. Feature importance describes predictive contribution, not causal relationships.
8. Predictions may be less reliable for observations that differ substantially from the training data.
9. The model may produce false positives and false negatives.
10. The model is developed for educational purposes and has not been established as a clinically validated diagnostic tool.

## 28. Future Improvements

1. Evaluate the model on additional representative datasets from different populations or clinical settings.
2. Investigate false negatives and false positives to identify patterns in misclassified observations.
3. Explore additional feature engineering and meaningful feature interactions.
4. Evaluate the stability of feature importance across cross-validation folds.
5. Compare additional hyperparameter configurations using a controlled validation process.
6. Investigate alternative classification thresholds to assess their effects on Recall, Precision, and Specificity.
7. Explore feature selection and dimensionality reduction techniques where appropriate.
8. Evaluate model calibration if reliable prediction probabilities are required.
9. Develop an API for serving predictions.
10. Build

## 29. Final Results

### Summary

The project developed an end-to-end machine learning workflow to classify breast cancer tumors as benign or malignant using the Breast Cancer Wisconsin (Diagnostic) dataset. The workflow included data preprocessing, exploratory data analysis, feature engineering, model comparison, stratified cross-validation, hyperparameter tuning, model evaluation, feature-importance analysis, and model persistence.

### Final Model

**Model:** Support Vector Machine (SVM) Classifier  
**Version:** 1.0  
**Selection Criterion:** Highest tuned cross-validation Recall, with lower cross-validation Recall standard deviation used as a secondary criterion.  
**Main Metric:** Recall (Malignant as the positive class)

| Metric | Final Result |
|---|---:|
| Tuned Cross-Validation Recall | 0.964706 |
| Tuned Cross-Validation Recall Std | 0.028818 |
| Test Accuracy | 0.973684 |
| Test Precision | 1.000000 |
| Test Recall | 0.928571 |
| Test F1 | 0.962963 |
| Test Specificity | 1.000000 |
| Test ROC-AUC | 0.964286 |
| Test PR-AUC | 0.954887 |

### Key Findings

1. Data preprocessing prepared the original features for model training and evaluation.
2. The Support Vector Machine achieved the highest tuned cross-validation Recall among the evaluated models.
3. The tuned model achieved a cross-validation Recall of **0.964706**, with a standard deviation of **0.028818** across five folds.
4. On the test set, the model achieved a Recall of **0.928571**, correctly identifying approximately 92.86% of malignant cases.
5. The model achieved a test Precision of **1.000000** and Specificity of **1.000000**, indicating no false-positive predictions on the test set.
6. Hyperparameter tuning improved cross-validation Recall from **0.947059** to **0.964706**, although the initial and tuned models produced identical test-set metrics.
7. Permutation importance can help identify influential input features, while recognizing that predictive importance does not establish causation.
8. The final model provides a classification baseline for distinguishing benign and malignant tumors. However, its performance on new data and different populations may differ.

**Important:** This model is intended for educational and predictive modeling purposes. It is not a clinically validated diagnostic tool and should not be used for medical decision-making.


## 30. Project Structure

```text
house-price-prediction/
 │
 ├── data/
 │   ├── raw/
 │   ├── external/
 │   └── processed/
 │
 ├── notebooks/
 │
 ├── src/
 │   ├── data/
 │   ├── features/
 │   ├── models/
 │   ├── evaluation/
 │   └── visualization/
 │
 ├── models/
 ├── outputs/
 ├── tests/
 ├── config/
 ├── scripts/
 ├── docs/
 │
 ├── README.md
 ├── requirements.txt
 └── .gitignore
```

## 31. References

### Dataset

-  [https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

### Documentation

- [Python Documentation](https://docs.python.org/3/) - Python language reference.
- [Pandas Documentation](https://pandas.pydata.org/docs/) - Data manipulation and analysis.
- [NumPy Documentation](https://numpy.org/doc/) - Numerical computing.
- [Scikit-learn Documentation](https://scikit-learn.org/stable/) - Preprocessing, pipelines, model training, evaluation, and hyperparameter tuning.
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/) - XGBoost regression and model configuration.
- [LightGBM Documentation](https://lightgbm.readthedocs.io/en/stable/) - LightGBM regression and model configuration.
- [Matplotlib Documentation](https://matplotlib.org/stable/) - Data visualization.
- [Seaborn Documentation](https://seaborn.pydata.org/) - Statistical data visualization.

### Research and Learning Resources

- [Scikit-learn Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) - Regression metrics and model evaluation.
- [Scikit-learn Cross-Validation Guide](https://scikit-learn.org/stable/modules/cross_validation.html) - Cross-validation strategies.
- [Scikit-learn Permutation Importance Guide](https://scikit-learn.org/stable/modules/permutation_importance.html) - Model interpretation using permutation importance.
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/) - Gradient boosting concepts and implementation.

### Development Tools

- [Jupyter Documentation](https://docs.jupyter.org/) - Interactive notebooks.
- [Visual Studio Code Documentation](https://code.visualstudio.com/docs) - Development environment and Python workflows.
- [Git Documentation](https://git-scm.com/doc) - Version control and project tracking.

## 32. Progress Log

### LOG - STARTUP
#### 2026-11-29

>**Task:** Project setup
>**What I Did:** Defined the project objective, problem type, and success criteria; created the project repository and folder structure; configured the environment, dependencies, Git, .gitignore, documentation, and progress log; obtained and organized the dataset.
>**Result:** Project environment, repository, documentation, and dataset were successfully set up.
>**Problem:** None.
>**Decision:** Proceed with detailed data understanding and analysis.
>**Next Step:** Data Preparation & Cleaning.

---

### LOG - DATA PREPARATION & CLEANING
#### 2026-11-30

> **Task:** Data Preparation and Cleaning  
> **What I Did:** Loaded and inspected the dataset; examined its structure, dimensions, data types, missing values, duplicates, outliers, inconsistencies, and target variable; used reusable functions to support data inspection and cleaning.  
> **Result:** Data quality was assessed, and the dataset was prepared for further analysis where necessary.  
> **Problem:** Any unresolved data quality issues or limitations were identified for further investigation.  
> **Decision:** Applied appropriate cleaning operations based on the findings while preserving valid data and avoiding unnecessary information loss.  
> **Next Step:** Exploratory Data Analysis (EDA).

---

### LOG - EDA
#### 2026-12-01

> **Task:** Exploratory Data Analysis (EDA)  
> **What I Did:** Analyzed the target variable and feature distributions; examined relationships between features and the target, correlations, outliers, and potential feature interactions; documented key patterns and findings.  
> **Result:** Identified important data patterns, potential predictors, distribution characteristics, and relationships to guide subsequent preprocessing and modeling decisions.  
> **Problem:** Some distributions, correlations, and unusual observations required careful consideration before applying transformations or removing features.  
> **Decision:** Used the findings to guide feature engineering, transformations, encoding, and outlier handling based on their potential impact on model performance.  
> **Next Step:** Feature Engineering.

---
### LOG - FEATURE ENGINEERING
#### 2026-12-01

> **Task:** Feature Engineering  
> **What I Did:** Separated the features (`X`) from the target (`y`); created additional features where appropriate; evaluated potential feature interactions and transformations; preserved the original dataset.  
> **Result:** The engineered features were prepared for evaluation during preprocessing and model development.  
> **Problem:** Assessed whether the new features introduced redundancy, multicollinearity, or unnecessary complexity.  
> **Decision:** Retain useful features based on their relevance and impact on model performance.  
> **Next Step:** Data Preprocessing Pipeline.

---

### LOG - DATA PREPROCESSING PIPELINE
#### 2026-10-01

> **Task:** Build the Data Preprocessing Pipeline  
> **What I Did:** Identified and applied appropriate preprocessing techniques for numerical and categorical features; organized transformations into a reusable pipeline; ensured preprocessing was fitted on training data only.  
> **Result:** A consistent preprocessing pipeline was established for model training, evaluation, and prediction.  
> **Problem:** Preprocessing requirements varied by feature type and model, requiring appropriate technique selection and validation.  
> **Decision:** Retain preprocessing steps that support data quality and model performance while preventing data leakage.  
> **Next Step:** Modeling.


---

### LOG - MODELING
#### 2026-12-16

> **Task:** Model Development and Evaluation  
> **What I Did:** Established a baseline model; trained and evaluated candidate regression models; applied cross-validation and hyperparameter tuning; compared performance metrics and analyzed prediction errors.  
> **Result:** Candidate models were evaluated and compared to identify the most suitable model based on predictive performance and generalization.  
> **Problem:** Differences in model performance and prediction errors required careful evaluation to avoid overfitting and unreliable conclusions.  
> **Decision:** Select the most suitable model based on cross-validation results, test performance, prediction errors, and generalization.  
> **Next Step:** Model Finalization.

---

### LOG - MODEL FINALIZATION
#### 2026-12-16

> **Task**: Finalize the Selected Model  
> **What I Did**: Reviewed the model development process; confirmed the selected model and its configuration; documented evaluation findings; saved relevant model artifacts, code, configuration, and results.  
> **Result**: The modeling process was completed, and the final outputs were organized for reproducibility and future reference.  
> **Problem**: Documented any unresolved limitations, technical issues, or areas requiring further improvement.  
> **Decision**: Finalized the project outputs based on the available evidence and documented any limitations affecting their use.  
> **Next Step**: Experiment Tracking.

---

### LOG - EXPERIMENT TRACKING
#### 2026-12-16

>**Task:** Record and track experiments
>**What I Did:** Documented candidate models, feature engineering, preprocessing, hyperparameters, evaluation metrics, observations, and model-selection decisions.
>**Result:** Experiment history and the reasoning behind the final model selection were documented for reproducibility.
>**Problem:** None.
>**Decision:** Maintain experiment records and version-control relevant project changes.
>**Next Step:** Pre-deployment.

#### 2026-12-16

>**Task:** Update project progress and version control
>**What I Did:** Updated the progress log, committed project changes, and pushed the changes to GitHub.
>**Result:** Project progress was documented, and the changes were pushed to the remote repository.
>**Problem:** None.
>**Decision:** Continue preparing the project for potential deployment.
>**Next Step:** Pre-deployment.

---

### LOG - PRE-DEPLOYMENT
#### 2026-12-16

>**Task:** Prepare the project for deployment
>**What I Did:** Cleaned the codebase, organized notebooks and source files, removed unnecessary files, added appropriate tests, checked reproducibility and dependencies, updated environment configuration and `.gitignore`, and reviewed project documentation.
>**Result:** The project structure was cleaned and organized, and reproducibility and deployment preparation were reviewed.
>**Problem:** The README and complete reproduction instructions still required final review and completion.
>**Decision:** Complete the remaining documentation and verify that the project can be reproduced from a clean environment.
>**Next Step:** Complete project documentation.

---
### LOG - FINALIZE
#### 2026-12-16

>**Task:** Finalize the project
>**What I Did:** Reviewed the final project files, README, and documentation; checked Git status; committed and pushed final changes; prepared a version release; organized portfolio materials and archived project notes.
>**Result:** The project was finalized, documented, version-controlled, and published.
>**Problem:** None.
>**Decision:** Mark the project as complete.
>**Next Step:** Start the next project.