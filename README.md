# Smart Lender — Loan Eligibility Prediction System

A machine-learning-powered Flask web app that predicts loan applicant
eligibility using Decision Tree, Random Forest, KNN, and XGBoost classifiers.

## Project Structure

```
smart_lender/
├── app.py                     # Flask application (routes + inference)
├── train_model.py              # Preprocessing + training of all 4 models
├── eda.py                       # Exploratory data analysis / chart generation
├── requirements.txt
├── Procfile                     # For IBM Cloud / Cloud Foundry deployment
├── data/
│   ├── generate_dataset.py      # Synthetic dataset generator
│   └── loan_data.csv            # 614-row loan applicant dataset
├── model/
│   ├── loan_model.pkl            # Saved best-performing classifier
│   ├── scaler.pkl                 # StandardScaler used at inference time
│   ├── encoders.pkl                # LabelEncoders for categorical fields
│   ├── feature_order.pkl            # Exact feature column order
│   └── model_metrics.json           # Accuracy comparison across models
├── static/
│   ├── css/style.css
│   └── images/                       # EDA charts (count/dist/bar plots)
└── templates/
    ├── base.html, index.html, predict.html, result.html, insights.html
```

## 1. Environment Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Regenerate the Dataset (optional — one is already included)

```bash
python data/generate_dataset.py
```

## 3. Run EDA (optional — charts are already included)

```bash
python eda.py
```

## 4. Train the Models

Handles missing-value imputation (mean for numeric, mode for categorical),
label-encodes categorical fields, scales features, trains all four
classifiers, evaluates them with a held-out test set + 5-fold cross
validation, and saves the best-performing model to `model/`.

```bash
python train_model.py
```

## 5. Run the Web App

```bash
python app.py
```

Visit `http://127.0.0.1:5000` — the home page shows model performance and
scenarios, `/predict` hosts the applicant form, and `/insights` shows the
EDA charts and full model comparison table.

## Deployment (IBM Cloud)

The included `Procfile` runs the app with `gunicorn`, ready for IBM Cloud
Foundry or Code Engine:

```bash
ibmcloud cf push smart-lender
```

Make sure `requirements.txt` is present in the deploy bundle (IBM Cloud's
Python buildpack installs it automatically) and that the `model/`, `data/`,
`static/`, and `templates/` folders are included in the push.

## Notes on the Dataset

This repo ships with a **synthetically generated** dataset (`data/loan_data.csv`)
structured identically to the classic Loan Prediction dataset (Gender, Married,
Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome,
LoanAmount, Loan_Amount_Term, Credit_History, Property_Area, Loan_Status),
including realistic missing-value patterns. Swap in your own CSV with the same
column names and re-run `train_model.py` to retrain on real data.

## Model Performance

See `model/model_metrics.json` or the `/insights` page for the full
train/test/cross-validation accuracy comparison across all four classifiers.
