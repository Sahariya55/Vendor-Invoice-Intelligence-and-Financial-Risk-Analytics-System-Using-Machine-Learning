# Invoice Intelligence Machine Learning Project

Freight cost prediction and invoice risk flagging with local SQLite training data and a Streamlit interface.

## 📌 Table of Contents

- Project Overview
- Business Objectives
- Data Sources
- Exploratory Data Analysis
- Models Used
- Evaluation Metrics
- Application
- Project Structure
- How to Run This Project

## 1. Project Overview

This project contains two machine learning workflows built around vendor invoice data. The first workflow predicts freight cost from invoice quantity and invoice dollars. The second workflow flags invoices for manual approval when the invoice appears inconsistent with purchase-level data or shows unusual delivery timing.

The implementation uses a local SQLite database, trains models in Python scripts, saves the selected artifacts in the `models/` folder, and exposes the predictions through a Streamlit app. The app lets the user switch between freight cost prediction and invoice risk flagging from a sidebar menu.

The overall flow is: load data from `data/inventory.db`, prepare features, train and evaluate candidate models, save the selected model files, and then use those saved models for inference in the application and helper scripts.

## 2. Business Objectives

- Estimate freight cost before or during invoice review so budgeting and procurement decisions can be made with a better cost estimate.
- Reduce manual review effort by flagging invoices that show a mismatch between invoice values and purchase-level totals or show abnormal receiving delay.
- Support faster finance operations by separating lower-risk invoices from cases that need human review.

## 3. Data Sources

- Local SQLite database: `data/inventory.db`
- Table used for freight prediction: `vendor_invoice`
- Tables used for invoice flagging: `vendor_invoice` and `purchases`
- The repository does not document an external upstream data source; the project reads directly from the local SQLite file.
- For invoice flagging, the project aggregates `purchases` by `PONumber` and joins the result to `vendor_invoice`.

## 4. Exploratory Data Analysis

- The notebooks inspect the available SQLite tables and preview the first few rows from each table.
- For freight prediction, the notebook checks correlation between `Quantity`, `Dollars`, and `Freight`, plots a correlation heatmap, and uses scatter plots to compare freight cost against quantity and dollars.
- The freight notebook also creates a `freight_per_unit` feature and compares values across lower and higher quantity ranges using quartiles.
- For invoice flagging, the notebook builds a merged dataset from `vendor_invoice` and aggregated `purchases`, checks missing values, reviews data types, and prints summary statistics.
- The invoice notebook plots the label distribution, creates a correlation heatmap, and compares flagged versus normal invoices with Welch t-tests across multiple numeric features.

## 5. Models Used

### Freight Cost Prediction

- Linear Regression
  - Purpose: baseline regression model for freight cost prediction.
  - Input features: `Quantity`, `Dollars`
  - Target variable: `Freight`
  - Selection logic: compared against the other regressors and evaluated with MAE, RMSE, and R².

- Decision Tree Regressor
  - Purpose: non-linear regression model for freight cost prediction.
  - Input features: `Quantity`, `Dollars`
  - Target variable: `Freight`
  - Selection logic: compared against the other regressors and evaluated with MAE, RMSE, and R².

- Random Forest Regressor
  - Purpose: ensemble regression model for freight cost prediction.
  - Input features: `Quantity`, `Dollars`
  - Target variable: `Freight`
  - Selection logic: the training script saves the model with the lowest MAE.

### Invoice Flagging

- Logistic Regression
  - Purpose: baseline classifier for invoice risk detection in the notebook experiments.
  - Input features: `invoice_quantity`, `invoice_dollars`, `Freight`, `total_brands`, `total_item_quantity`, `days_po_to_invoice`, `total_item_dollars`
  - Target variable: `flag_invoice`

- Decision Tree Classifier
  - Purpose: non-linear classifier for invoice risk detection in the notebook experiments.
  - Input features: same notebook feature set as above.
  - Target variable: `flag_invoice`

- Random Forest Classifier
  - Purpose: final classifier used in the training script and application.
  - Input features: `invoice_quantity`, `invoice_dollars`, `Freight`, `total_item_quantity`, `total_item_dollars`
  - Target variable: `flag_invoice`
  - Selection logic: tuned with `GridSearchCV` using F1-score and saved as the final classifier artifact.

## 6. Evaluation Metrics

- Freight prediction: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R².
- Invoice flagging: Accuracy and classification report output in the training script.
- Invoice flagging tuning: F1-score is used as the `GridSearchCV` scoring metric.
- Notebook diagnostics also include confusion matrices for the classifier experiments.

## 7. Application

The application is a Streamlit dashboard named `Vendor Invoice Intelligence Portal`.

- Framework used: Streamlit
- User inputs for freight prediction: `Quantity` and `Invoice Dollars`
- User inputs for invoice flagging: `Invoice Quantity`, `Freight Cost`, `Invoice Dollars`, `Total Item Quantity`, and `Total Item Dollars`
- Outputs generated: estimated freight cost, invoice risk probability, and a manual-approval versus auto-approval decision
- Main functionality: a sidebar lets the user switch between the two prediction modules and submit one record at a time through a form

## 8. Project Structure

```text
.
├── app.py
├── data/
│   └── inventory.db
├── freight_cost_prediction/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
├── inference/
│   ├── predict_freight.py
│   └── predict_invoice_flag.py
├── invoice_flagging/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
├── models/
│   ├── predict_flag_invoice.pkl
│   ├── predict_freight_model.pkl
│   └── scaler.pkl
├── notebooks/
│   ├── Invoice_Flagging.ipynb
│   └── Predicting_Freight_Cost.ipynb
├── requirements.txt
└── README.md
```

- `app.py`: Streamlit UI that exposes both prediction workflows.
- `data/`: local SQLite database used for training and notebook analysis.
- `freight_cost_prediction/`: freight regression data preparation, model comparison, and training.
- `invoice_flagging/`: invoice label creation, feature scaling, classifier training, and evaluation.
- `inference/`: helper scripts used by the app and for local prediction testing.
- `models/`: saved model artifacts and scaler used by inference.
- `notebooks/`: exploratory analysis and model experiments for both use cases.

## 9. How to Run This Project

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the scripts from the repository root. The training code resolves the SQLite database from the project folder at `data/inventory.db`, and the invoice flagging pipeline saves the scaler under `models/`.

4. Train the freight cost model:

```bash
python freight_cost_prediction/train.py
```

5. Train the invoice flagging model:

```bash
python invoice_flagging/train.py
```

6. Run the inference scripts for local checks:

```bash
python inference/predict_freight.py
python inference/predict_invoice_flag.py
```

7. Launch the Streamlit application:

```bash
streamlit run app.py
```