# Breast Cancer Diagnosis Prediction

A machine learning project that predicts whether a breast mass is malignant or benign using the Breast Cancer Wisconsin (Diagnostic) dataset. The project covers data preparation, exploratory data analysis, feature engineering, feature selection, classification model comparison, hyperparameter tuning, evaluation, and feature importance analysis.

## Project Overview

**Objective:** Predict breast cancer diagnosis (`diagnosis`) using measurements extracted from digitized images of fine needle aspirates (FNA) of breast masses.

**Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset, Kaggle.

**Problem Type:** Supervised Learning, Binary Classification.

**Final Model:** Support Vector Machine (SVM) Classifier, selected based on the highest tuned cross-validation Recall.

**Main Evaluation Metric:** Recall, with malignant cases treated as the positive class.

**Tools and Technologies:**
- Python 3.12
- pandas and NumPy
- scikit-learn
- XGBoost, LightGBM, and CatBoost
- Matplotlib and Seaborn
- Joblib
- VS Code and Jupyter notebooks
- Git and GitHub

## Dataset

The Breast Cancer Wisconsin (Diagnostic) dataset contains 569 observations and 30 numerical predictor features. The commonly distributed CSV contains 33 columns, including the identifier, target variable, 30 predictors, and an additional empty column named `Unnamed: 32`.

The features describe 10 characteristics of breast masses, each represented by three measurements: mean, standard error (`se`), and worst.

These characteristics include:
- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave points
- Symmetry
- Fractal dimension

**Target variable:** `diagnosis`

The target contains two classes:

| Original Label | Encoded Label | Description |
|---|---:|---|
| B | 0 | Benign (non-cancerous) |
| M | 1 | Malignant (cancerous) |

**Dataset distribution:**

| Class | Observations |
|---|---:|
| Benign | 357 |
| Malignant | 212 |
| Total | 569 |

**Dataset source:** [Kaggle: Breast Cancer Wisconsin (Diagnostic) Data Set](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

Download the dataset from Kaggle and place the CSV file in the project's `data/raw/` directory using the filename expected by the notebooks: `breast_cancer_diagnosis.csv`.

The `id` column is an identifier and should not be used as a predictive feature. The empty `Unnamed: 32` column should also be removed during data cleaning.

## Project Workflow

The project follows an end-to-end machine learning workflow:

1. **Data loading:** Load the dataset into pandas DataFrames.
2. **Data inspection:** Examine the dataset shape, data types, descriptive statistics, missing values, duplicates, and target distribution.
3. **Exploratory data analysis:** Investigate feature distributions, relationships between tumor measurements, and differences between benign and malignant cases.
4. **Data cleaning:** Investigate missing values, duplicate records, invalid values, identifiers, and unnecessary columns.
5. **Feature engineering:** Investigate useful transformations and derived features where appropriate.
6. **Feature selection:** Examine feature correlations, multicollinearity, and redundant predictors.
7. **Data splitting:** Separate training and testing data using an 80/20 stratified split.
8. **Preprocessing:** Apply numerical imputation, feature scaling, and other required transformations using scikit-learn pipelines.
9. **Baseline model:** Train Logistic Regression as the initial classification model.
10. **Model training:** Train and compare multiple classification algorithms.
11. **Model evaluation:** Evaluate models using stratified cross-validation and test-set classification metrics.
12. **Hyperparameter tuning:** Search for better model configurations using GridSearchCV.
13. **Error analysis:** Investigate false positives, false negatives, and other classification errors.
14. **Feature importance:** Use permutation importance to investigate the contribution of input features to predictive performance.
15. **Model selection:** Select the model with the highest tuned cross-validation Recall, using lower Recall standard deviation as a secondary criterion.
16. **Model persistence:** Save the selected model and preprocessing pipeline using Joblib.

## Models Compared

The following classification algorithms were evaluated:

- Logistic Regression
- Ridge Classifier
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)
- Decision Tree Classifier
- Random Forest Classifier
- Extra Trees Classifier
- Gradient Boosting Classifier
- XGBoost Classifier
- LightGBM Classifier
- CatBoost Classifier
- K-Nearest Neighbors (KNN) Classifier
- Support Vector Classifier (SVC)
- Gaussian Naive Bayes

Logistic Regression was used as the baseline model.

The final model was selected based primarily on tuned cross-validation Recall, with cross-validation Recall standard deviation used to assess consistency across folds.

## Model Performance

The Support Vector Machine (SVM) Classifier was selected as the final model because it achieved the highest tuned cross-validation Recall among the evaluated models.

### Initial Model

The initial Support Vector Machine performance was:

| Metric | Result |
|---|---:|
| Cross-validation Recall | 0.947059 |
| Cross-validation Recall Standard Deviation | 0.034300 |
| Test Accuracy | 0.973684 |
| Test Precision | 1.000000 |
| Test Recall | 0.928571 |
| Test F1 | 0.962963 |
| Test Specificity | 1.000000 |
| Test ROC-AUC | 0.964286 |
| Test PR-AUC | 0.954887 |

### Tuned Model

The selected hyperparameters were determined through GridSearchCV using 5-fold stratified cross-validation.

**Best Hyperparameters:**

```text
C: 10.0
class_weight: None
kernel: rbf
```

The tuned model achieved:

| Metric | Result |
|---|---:|
| Cross-validation Recall | 0.964706 |
| Cross-validation Recall Standard Deviation | 0.028818 |
| Test Accuracy | 0.973684 |
| Test Precision | 1.000000 |
| Test Recall | 0.928571 |
| Test F1 | 0.962963 |
| Test Specificity | 1.000000 |
| Test ROC-AUC | 0.964286 |
| Test PR-AUC | 0.954887 |

### Interpreting the Results

- **Accuracy:** Measures the proportion of all predictions that are correct. Higher is better.
- **Precision:** Measures the proportion of predicted malignant cases that are actually malignant. Higher is better.
- **Recall (Sensitivity):** Measures the proportion of actual malignant cases correctly identified. Higher is particularly important for this project.
- **F1-Score:** Combines Precision and Recall into a single metric. Higher is better.
- **Specificity:** Measures the proportion of actual benign cases correctly identified. Higher is better.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes across classification thresholds. Higher is better.
- **PR-AUC:** Summarizes the Precision-Recall relationship using Average Precision. Higher is better.
- **Cross-validation Recall Standard Deviation:** Measures the variation in Recall across cross-validation folds. Lower indicates more consistent performance.

Hyperparameter tuning improved cross-validation Recall from **0.947059** to **0.964706** and reduced its standard deviation from **0.034300** to **0.028818**.

However, the initial and tuned models produced identical test-set metrics.

The tuned model achieved a test Recall of **0.928571**, meaning it correctly identified approximately 92.86% of malignant cases in the test set. Its test Precision and Specificity were both **1.000000**, indicating no false-positive predictions on the test set.

Model selection was based on cross-validation performance rather than repeatedly selecting models using test-set results.

## Feature Importance

Permutation importance was used to investigate how shuffling individual input features affected the selected model's predictive performance.

The numerical feature-importance rankings and values are not included here because the final permutation-importance results have not yet been confirmed.

**Important:** Permutation importance measures predictive usefulness, not causation. Correlated features can also influence the interpretation of individual importance scores.

## Project Structure

The following structure is based on the project report. Adjust filenames and directories to match the actual repository.

```text
breast-cancer-diagnosis-prediction/
│
├── data/
│   ├── raw/
│   │   └── breast_cancer_diagnosis.csv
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
│   └── best_classification_model.joblib
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── tests/
├── config/
├── scripts/
├── docs/
│
├── README.md
├── requirements.txt
└── .gitignore
```

- `data/` — Dataset files and processed data.
- `data/raw/` — Original downloaded dataset.
- `data/external/` — Additional datasets, if required.
- `data/processed/` — Cleaned or transformed datasets.
- `notebooks/` — Notebooks containing data analysis and experiments.
- `src/` — Reusable Python modules for data processing, feature engineering, modeling, evaluation, and visualization.
- `models/` — Saved classification model and preprocessing pipeline.
- `outputs/figures/` — Generated visualizations.
- `outputs/tables/` — Generated evaluation tables and model comparison results.
- `tests/` — Tests for data validation, preprocessing, and model predictions.
- `config/` — Project configuration files.
- `scripts/` — Reusable execution scripts.
- `docs/` — Additional project documentation.
- `requirements.txt` — Python package dependencies.
- `.gitignore` — Files and directories that Git should not track.
- `README.md` — Project documentation.

Only include directories and filenames that actually exist in the repository. Large datasets and generated model files may be better kept outside Git or managed using an appropriate data-versioning approach.

## Getting Started

### 1. Install Prerequisites

Install:

- Git
- Python 3.12 or another compatible Python version
- VS Code or JupyterLab

Verify that Python and Git are available:

```bash
python --version
git --version
```

### 2. Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/YOUR_USERNAME/breast-cancer-diagnosis-prediction.git
cd breast-cancer-diagnosis-prediction
```

Replace the example GitHub URL with the actual URL of your repository.

Cloning an existing repository already configures the remote named `origin`. You do not need to run `git init` or `git remote add origin` after cloning.

### 3. Create a Virtual Environment

Create a project-specific virtual environment:

```bash
python -m venv .venv
```

A virtual environment isolates this project's Python packages from other projects and the system-wide Python installation.

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Git Bash:**

```bash
source .venv/Scripts/activate
```

After activation, your terminal will usually display `(.venv)` at the beginning of the command prompt.

If PowerShell blocks activation because of its execution policy, you can use Git Bash or consult the official Python documentation for the appropriate activation guidance.

### 5. Verify the Environment

With the virtual environment activated, run:

```bash
python --version
where.exe python
python -m pip --version
```

On Windows, `where.exe python` should list the virtual environment's Python executable first.

The `python -m pip --version` command should also indicate that pip belongs to the virtual environment.

### 6. Install Dependencies

Upgrade pip within the active virtual environment:

```bash
python -m pip install --upgrade pip
```

Install the project's dependencies:

```bash
python -m pip install -r requirements.txt
```

Important: Always activate `.venv` before installing packages, and use `python -m pip` instead of a standalone `pip` command. This helps ensure that packages are installed into the intended Python environment.

If the repository does not yet contain `requirements.txt`, install the necessary packages:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib xgboost lightgbm catboost jupyter
```

Then generate the dependency file:

```bash
python -m pip freeze > requirements.txt
```

Review the generated file before committing it. Ideally, it should reflect the packages required by the project rather than unrelated packages installed in the environment.

### 7. Open the Notebook

With the virtual environment activated, open the project in VS Code and select the `.venv` Python environment as the notebook kernel.

Alternatively, launch Jupyter:

```bash
python -m jupyter lab
```

Open the project's notebook and execute the cells in their intended order.

### 8. Obtain the Dataset

Download the dataset from the [Kaggle Breast Cancer Wisconsin (Diagnostic) dataset page](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).

Place the CSV file in `data/raw/` using the filename expected by the notebook:

```text
breast_cancer_diagnosis.csv
```

If the dataset is not included in the repository, ensure that the download instructions and expected path are documented.

## Reproducibility

For consistent results:

- Use the documented Python environment and dependencies.
- Set the random seed to `42` where supported.
- Keep training and test data separate.
- Use an 80/20 stratified train-test split.
- Fit preprocessing steps using training data only.
- Use 5-fold stratified cross-validation for model comparison and hyperparameter tuning.
- Evaluate the final selected model on held-out test data.
- Use Recall as the primary model-selection metric, with its cross-validation standard deviation as a secondary consideration.
- Record model configurations and evaluation metrics.
- Save the fitted preprocessing and prediction pipeline.

Results can vary if package versions, random seeds, data splits, or preprocessing procedures differ.

## Limitations and Future Improvements

The project has several limitations:

- The dataset may not represent all populations, demographic groups, or clinical settings.
- Test results may not fully represent performance on future, unseen data.
- Correlated features can affect the interpretation of permutation importance.
- The model may produce false negatives and false positives.
- The model has not been clinically validated.

Potential improvements include:

- Evaluating the model on additional representative datasets from different populations or clinical settings.
- Investigating false negatives and false positives.
- Exploring additional feature engineering and meaningful feature interactions.
- Evaluating feature-importance stability across cross-validation folds.
- Investigating alternative classification thresholds.
- Exploring feature selection and dimensionality reduction.
- Evaluating probability calibration where reliable prediction probabilities are required.
- Building an API or user-facing application for predictions.
- Monitoring prediction performance and data quality if the model is deployed.

The model's performance on the original test split does not guarantee equivalent performance on new data or different clinical environments.

**Medical Disclaimer:** This project is intended for educational and machine learning experimentation purposes. The model is not a clinically validated diagnostic tool and must not be used for medical diagnosis or treatment decisions.

## References

### Dataset

- [Kaggle: Breast Cancer Wisconsin (Diagnostic) Data Set](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/)

### Documentation

- [Python Documentation](https://docs.python.org/3/) — Python language reference.
- [Python `venv` Documentation](https://docs.python.org/3/library/venv.html) — Virtual environment management.
- [pip Documentation](https://pip.pypa.io/en/stable/) — Python package installation and management.
- [pandas Documentation](https://pandas.pydata.org/docs/) — Data manipulation and analysis.
- [NumPy Documentation](https://numpy.org/doc/) — Numerical computing.
- [scikit-learn Documentation](https://scikit-learn.org/stable/) — Preprocessing, pipelines, classification, evaluation, and hyperparameter tuning.
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/) — Gradient boosting.
- [LightGBM Documentation](https://lightgbm.readthedocs.io/en/stable/) — Gradient boosting.
- [CatBoost Documentation](https://catboost.ai/docs/) — Gradient boosting.
- [Matplotlib Documentation](https://matplotlib.org/stable/) — Data visualization.
- [Seaborn Documentation](https://seaborn.pydata.org/) — Statistical data visualization.
- [Joblib Documentation](https://joblib.readthedocs.io/en/stable/) — Model persistence and serialization.

### Research and Learning Resources

- [Scikit-learn Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) — Classification metrics and model evaluation.
- [Scikit-learn Cross-Validation Guide](https://scikit-learn.org/stable/modules/cross_validation.html) — Cross-validation strategies.
- [Scikit-learn Permutation Importance Guide](https://scikit-learn.org/stable/modules/permutation_importance.html) — Model interpretation using permutation importance.
- [Scikit-learn Grid Search Guide](https://scikit-learn.org/stable/modules/grid_search.html) — Hyperparameter optimization.

## Author

Samuel Ablordeppey

GitHub: [samuelablorh](https://github.com/samuelablorh)