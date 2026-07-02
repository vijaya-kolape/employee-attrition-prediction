"""
app.py
-------
Flask web application for Employee Attrition Prediction.

Routes:
    /            -> Home page with the prediction form
    /predict     -> Handles form submission, runs the ML model, shows result
    /dashboard   -> Shows model performance metrics & plots (for viva/demo)
    /api/predict -> JSON API endpoint (for Postman / external integration)

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import json
import joblib
from flask import Flask, render_template, request, jsonify

from src.data_preprocessing import preprocess_single_record

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained artifacts ONCE at startup (not on every request) for speed.
# ---------------------------------------------------------------------------
model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))

with open(os.path.join(MODEL_DIR, "model_info.json")) as f:
    MODEL_INFO = json.load(f)

DEPARTMENTS = list(encoders["Department"].classes_)
JOB_ROLES = list(encoders["JobRole"].classes_)
GENDERS = list(encoders["Gender"].classes_)
MARITAL_STATUSES = list(encoders["MaritalStatus"].classes_)
EDUCATION_FIELDS = list(encoders["EducationField"].classes_)
OVERTIME_OPTIONS = list(encoders["OverTime"].classes_)
TRAVEL_OPTIONS = list(encoders["BusinessTravel"].classes_)


def build_record_from_form(form):
    """Convert the raw Flask form data into the dict shape the model pipeline expects."""
    return {
        "Age": int(form["Age"]),
        "Department": form["Department"],
        "JobRole": form["JobRole"],
        "Gender": form["Gender"],
        "MaritalStatus": form["MaritalStatus"],
        "EducationField": form["EducationField"],
        "Education": int(form["Education"]),
        "MonthlyIncome": float(form["MonthlyIncome"]),
        "DailyRate": float(form.get("DailyRate", 800)),
        "HourlyRate": float(form.get("HourlyRate", 65)),
        "MonthlyRate": float(form.get("MonthlyRate", 14000)),
        "PercentSalaryHike": float(form.get("PercentSalaryHike", 15)),
        "DistanceFromHome": int(form["DistanceFromHome"]),
        "TotalWorkingYears": int(form["TotalWorkingYears"]),
        "YearsAtCompany": int(form["YearsAtCompany"]),
        "YearsInCurrentRole": int(form.get("YearsInCurrentRole", form["YearsAtCompany"])),
        "YearsSinceLastPromotion": int(form.get("YearsSinceLastPromotion", 0)),
        "YearsWithCurrManager": int(form.get("YearsWithCurrManager", form["YearsAtCompany"])),
        "NumCompaniesWorked": int(form["NumCompaniesWorked"]),
        "TrainingTimesLastYear": int(form.get("TrainingTimesLastYear", 2)),
        "JobLevel": int(form["JobLevel"]),
        "JobInvolvement": int(form["JobInvolvement"]),
        "JobSatisfaction": int(form["JobSatisfaction"]),
        "EnvironmentSatisfaction": int(form["EnvironmentSatisfaction"]),
        "RelationshipSatisfaction": int(form.get("RelationshipSatisfaction", 3)),
        "WorkLifeBalance": int(form["WorkLifeBalance"]),
        "PerformanceRating": int(form.get("PerformanceRating", 3)),
        "OverTime": form["OverTime"],
        "BusinessTravel": form["BusinessTravel"],
        "StockOptionLevel": int(form.get("StockOptionLevel", 0)),
    }


def run_prediction(record):
    X = preprocess_single_record(record, encoders, scaler, feature_columns)
    pred = model.predict(X)[0]
    proba = float(model.predict_proba(X)[0][1])

    if proba >= 0.7:
        risk_level = "High Risk"
    elif proba >= 0.4:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    return {
        "prediction": "Yes" if pred == 1 else "No",
        "probability": round(proba * 100, 2),
        "risk_level": risk_level,
    }


@app.route("/")
def home():
    return render_template(
        "index.html",
        departments=DEPARTMENTS,
        job_roles=JOB_ROLES,
        genders=GENDERS,
        marital_statuses=MARITAL_STATUSES,
        education_fields=EDUCATION_FIELDS,
        overtime_options=OVERTIME_OPTIONS,
        travel_options=TRAVEL_OPTIONS,
        model_name=MODEL_INFO["best_model_name"],
    )


@app.route("/predict", methods=["POST"])
def predict():
    record = build_record_from_form(request.form)
    result = run_prediction(record)
    return render_template(
        "result.html",
        result=result,
        record=record,
        model_name=MODEL_INFO["best_model_name"],
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API for programmatic access, e.g. curl / Postman / another app."""
    data = request.get_json(force=True)
    try:
        result = run_prediction(data)
        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", info=MODEL_INFO)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
