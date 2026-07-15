"""
Smart Lender - Loan Eligibility Prediction System
Flask web application that serves the trained classification model for
real-time loan eligibility predictions.
"""
import json
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained artifacts once at startup
# ---------------------------------------------------------------------------
model = joblib.load("model/loan_model.pkl")
scaler = joblib.load("model/scaler.pkl")
encoders = joblib.load("model/encoders.pkl")
feature_order = joblib.load("model/feature_order.pkl")

with open("model/model_metrics.json") as f:
    METRICS = json.load(f)

CATEGORICAL_FIELDS = ["Gender", "Married", "Dependents", "Education",
                       "Self_Employed", "Property_Area"]


@app.route("/")
def home():
    return render_template("index.html", metrics=METRICS)


@app.route("/predict", methods=["GET"])
def predict_form():
    return render_template("predict.html")


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form

    raw_input = {
        "Gender": form.get("gender"),
        "Married": form.get("married"),
        "Dependents": form.get("dependents"),
        "Education": form.get("education"),
        "Self_Employed": form.get("self_employed"),
        "ApplicantIncome": float(form.get("applicant_income", 0) or 0),
        "CoapplicantIncome": float(form.get("coapplicant_income", 0) or 0),
        "LoanAmount": float(form.get("loan_amount", 0) or 0),
        "Loan_Amount_Term": float(form.get("loan_term", 360) or 360),
        "Credit_History": float(form.get("credit_history", 1) or 1),
        "Property_Area": form.get("property_area"),
    }

    # Encode categorical fields using the saved LabelEncoders
    encoded = dict(raw_input)
    for field in CATEGORICAL_FIELDS:
        le = encoders[field]
        value = raw_input[field]
        if value in le.classes_:
            encoded[field] = int(le.transform([value])[0])
        else:
            # Unseen category -> fall back to the most frequent class
            encoded[field] = 0

    # Build the feature vector in the exact order used during training
    feature_vector = np.array([[encoded[col] for col in feature_order]])
    scaled_vector = scaler.transform(feature_vector)

    prediction = model.predict(scaled_vector)[0]
    probability = model.predict_proba(scaled_vector)[0]
    confidence = round(float(max(probability)) * 100, 1)

    approved = bool(prediction == 1)

    # Simple, human-readable risk factors to accompany the decision
    reasons = []
    if raw_input["Credit_History"] == 0:
        reasons.append("No / poor credit history on record")
    if raw_input["Self_Employed"] == "Yes" and raw_input["ApplicantIncome"] < 4000:
        reasons.append("Irregular self-employment income")
    combined_income = raw_input["ApplicantIncome"] + raw_input["CoapplicantIncome"]
    if raw_input["LoanAmount"] * 1000 > combined_income * 60:
        reasons.append("Requested loan amount is high relative to income")
    if not reasons and approved:
        reasons.append("Stable income and clean credit history")
    if not reasons and not approved:
        reasons.append("Overall applicant profile falls below the approval threshold")

    return render_template(
        "result.html",
        approved=approved,
        confidence=confidence,
        reasons=reasons,
        applicant=raw_input,
        best_model=METRICS["best_model"],
    )


@app.route("/insights")
def insights():
    return render_template("insights.html", metrics=METRICS)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
