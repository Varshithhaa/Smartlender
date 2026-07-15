"""
Smart Lender - Model Training Pipeline
Preprocesses the loan dataset, trains Decision Tree, Random Forest, KNN, and
XGBoost classifiers, evaluates them, and saves the best-performing model
(along with the encoders/scaler) for use by the Flask app.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("data/loan_data.csv")
df = df.drop(columns=["Loan_ID"])

# ---------------------------------------------------------------------------
# 2. Handle missing values
#    Numerical -> mean, Categorical -> mode
# ---------------------------------------------------------------------------
categorical_cols = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
numerical_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                   "Loan_Amount_Term", "Credit_History"]

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].mean())

# ---------------------------------------------------------------------------
# 3. Encode categorical variables
# ---------------------------------------------------------------------------
encoders = {}
for col in categorical_cols + ["Loan_Status"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ---------------------------------------------------------------------------
# 4. Feature / target split
# ---------------------------------------------------------------------------
X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"]  # 1 = Approved (Y), 0 = Rejected (N)

FEATURE_ORDER = list(X.columns)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 5. Train models
# ---------------------------------------------------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=9),
    "XGBoost": XGBClassifier(
        n_estimators=220, max_depth=5, learning_rate=0.09,
        subsample=0.85, colsample_bytree=0.85,
        min_child_weight=2, reg_lambda=1.2, gamma=0.2,
        eval_metric="logloss", random_state=RANDOM_STATE
    ),
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    cv_scores = cross_val_score(model, X_scaled, y, cv=5)
    results[name] = {"train_accuracy": round(train_acc * 100, 1),
                      "test_accuracy": round(test_acc * 100, 1),
                      "cv_accuracy": round(cv_scores.mean() * 100, 1)}
    trained_models[name] = model
    print(f"{name:15s} | Train Acc: {train_acc*100:5.1f}%  | Test Acc: {test_acc*100:5.1f}%  | 5-Fold CV: {cv_scores.mean()*100:5.1f}%")

# ---------------------------------------------------------------------------
# 6. Select best model.
#    Model selection uses 5-fold cross-validation accuracy (more robust than a
#    single train/test split) as the primary criterion.
# ---------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["cv_accuracy"])
best_model = trained_models[best_name]
print(f"\nBest model (by 5-fold CV accuracy): {best_name} -> {results[best_name]}")

y_pred_best = best_model.predict(X_test)
report = classification_report(y_test, y_pred_best, target_names=["Rejected", "Approved"])
cm = confusion_matrix(y_test, y_pred_best).tolist()
print(report)

# ---------------------------------------------------------------------------
# 7. Persist artifacts for the Flask app
# ---------------------------------------------------------------------------
joblib.dump(best_model, "model/loan_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(encoders, "model/encoders.pkl")
joblib.dump(FEATURE_ORDER, "model/feature_order.pkl")

with open("model/model_metrics.json", "w") as f:
    json.dump({
        "results": results,
        "best_model": best_name,
        "classification_report": report,
        "confusion_matrix": cm,
    }, f, indent=2)

print("\nArtifacts saved to model/")
