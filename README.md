# Bank Marketing and Adult Census: Comparing Three Classifiers

End-to-end machine-learning course project for **AIN3101 Machine Learning (Fall 2026)**,
School of Artificial Intelligence & Data Management, Badr University in Assiut.

Supervisor: **Dr. Abdel Rahman Hedar**

## Team

| Name | ID |
|---|---|
| Mohamed Hany Mohamed | 2024023492 |
| Mohamed Mohamed Fahmy | 2024019547 |

## What the project does

Binary classification on two datasets, using three model families on each one:

| Family | Model | Tuned parameter(s) |
|---|---|---|
| Linear | Logistic Regression | `C` in {0.01, 0.1, 1, 10} |
| Tree ensemble | Random Forest | `n_estimators` in {100, 200}, `max_depth` in {10, 20, None} |
| Instance-based | k-NN | `n_neighbors` in {3, 5, 11, 21} |

* Same preprocessing pipeline (imputation, scaling, one-hot encoding) for every model; it is fitted on training data only.
* Same stratified 80/20 split (`random_state=42`) for every model.
* Hyper-parameters tuned with 5-fold cross-validation on the training set (scoring: F1 of the positive class); the test set is used once for the final evaluation.
* Metrics: accuracy, precision, recall, F1, confusion matrix, plus train-vs-test F1 to diagnose over/under-fitting.

## Repository contents

| File | Description |
|---|---|
| `ML_Project.ipynb` | The full code, already executed (outputs included). Reproduces every number and figure in the report. |
| `ML_Project_Report.pdf` | Scientific report (7 pages). |
| `bank-full.csv`, `adult.csv` | The two datasets (see licences below). |
| `fig1_metrics.png` ... `fig4_overfitting.png` | Figures produced by the notebook and used in the report. |
| `requirements.txt` | Python dependencies. |

## How to run

Requires Python 3.10 or newer.

```bash
# 1. get the project
git clone https://github.com/mohamed-sho3ib/bank-adult-classification.git
cd bank-adult-classification

# 2. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. run the notebook
jupyter notebook ML_Project.ipynb  # then: Kernel > Restart & Run All
```

To execute it from the command line instead:

```bash
jupyter nbconvert --to notebook --execute ML_Project.ipynb --output ML_Project.ipynb
```

Keep the two CSV files in the same folder as the notebook (it reads them with relative paths).
Runtime: about 5 minutes on a single CPU core (the grid searches for k-NN and Random Forest dominate).
The notebook saves the four figures in the working folder.

## Results (test set)

| Dataset | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Bank Marketing | Logistic Regression | 0.8936 | 0.6678 | 0.1805 | 0.2842 |
| Bank Marketing | Random Forest | 0.8954 | 0.6373 | 0.2457 | **0.3547** |
| Bank Marketing | k-NN | 0.8819 | 0.4904 | 0.2420 | 0.3241 |
| Adult Census | Logistic Regression | 0.8508 | 0.7345 | 0.5963 | 0.6582 |
| Adult Census | Random Forest | 0.8566 | 0.7600 | 0.5918 | **0.6655** |
| Adult Census | k-NN | 0.8443 | 0.7045 | 0.6097 | 0.6537 |

Majority-class baselines: accuracy 0.883 (Bank) and 0.759 (Adult). See the report for the discussion.

## Datasets, sources and licences

Both files were downloaded from Kaggle, where they are copies of the original UCI Machine Learning Repository datasets:

* Bank Marketing: https://www.kaggle.com/datasets/edith2021/bank-marketing-campaign
* Adult Census Income: https://www.kaggle.com/datasets/uciml/adult-census-income

The original source and licence are those of UCI:

| Dataset | File | Original source | Licence |
|---|---|---|---|
| Bank Marketing | `bank-full.csv` (45,211 rows, `;`-separated) | Moro, S., Rita, P., Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 | CC BY 4.0 |
| Adult (Census Income) | `adult.csv` (32,561 rows; the UCI training partition) | Becker, B., Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 | CC BY 4.0 |

CC BY 4.0 allows sharing and adaptation with appropriate credit, which is given above.

## Data preparation decisions

* **Bank Marketing:** the `duration` column is removed (known only after the call, so it leaks the outcome); the value `unknown` is kept as its own category.
* **Adult:** `?` is converted to missing values and imputed (most frequent); 24 duplicate rows are removed; `fnlwgt` (census sampling weight) and `education` (redundant with `education.num`) are dropped.

## Reproducibility note

All randomness is controlled by `RANDOM_STATE = 42`. The numbers above were obtained with
scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.4, matplotlib 3.11.2 and seaborn 0.13.2.
With different library versions, small differences in the 4th decimal can appear (we observed this for k-NN on Adult).
