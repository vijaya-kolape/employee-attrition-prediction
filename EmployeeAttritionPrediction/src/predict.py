"""
predict.py
-----------
Simple command-line utility to test the trained model on a sample
employee record without needing to run the Flask app.

Usage:
    python src/predict.py
"""

import os
import joblib
from data_preprocessing import preprocess_single_record

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
    feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    return model, scaler, encoders, feature_columns


def predict_employee(record, model, scaler, encoders, feature_columns):
    X = preprocess_single_record(record, encoders, scaler, feature_columns)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1]
    return {
        "prediction": "Yes (Likely to Leave)" if pred == 1 else "No (Likely to Stay)",
        "attrition_probability": round(float(proba) * 100, 2),
    }


# Example: an at-risk looking employee profile
SAMPLE_EMPLOYEE = {
    "Age": 24,
    "Department": "Sales",
    "JobRole": "Sales Representative",
    "Gender": "Male",
    "MaritalStatus": "Single",
    "EducationField": "Marketing",
    "Education": 2,
    "MonthlyIncome": 2600,
    "DailyRate": 400,
    "HourlyRate": 45,
    "MonthlyRate": 8000,
    "PercentSalaryHike": 12,
    "DistanceFromHome": 22,
    "TotalWorkingYears": 2,
    "YearsAtCompany": 1,
    "YearsInCurrentRole": 1,
    "YearsSinceLastPromotion": 0,
    "YearsWithCurrManager": 1,
    "NumCompaniesWorked": 3,
    "TrainingTimesLastYear": 1,
    "JobLevel": 1,
    "JobInvolvement": 2,
    "JobSatisfaction": 1,
    "EnvironmentSatisfaction": 2,
    "RelationshipSatisfaction": 2,
    "WorkLifeBalance": 1,
    "PerformanceRating": 3,
    "OverTime": "Yes",
    "BusinessTravel": "Travel_Frequently",
    "StockOptionLevel": 0,
}


if __name__ == "__main__":
    model, scaler, encoders, feature_columns = load_artifacts()
    result = predict_employee(SAMPLE_EMPLOYEE, model, scaler, encoders, feature_columns)
    print("Sample Employee Prediction:")
    print(result)
