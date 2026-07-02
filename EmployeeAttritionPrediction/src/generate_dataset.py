"""
generate_dataset.py
--------------------
Generates a realistic, synthetic Employee Attrition dataset (inspired by the
structure of the popular IBM HR Analytics Employee Attrition dataset).

Run this once to create dataset/employee_attrition.csv
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N = 1600  # number of employee records


def generate_dataset(n=N):
    departments = ["Sales", "Research & Development", "Human Resources"]
    dept_probs = [0.35, 0.55, 0.10]

    job_roles = {
        "Sales": ["Sales Executive", "Sales Representative", "Manager"],
        "Research & Development": [
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Research Director",
        ],
        "Human Resources": ["Human Resources", "HR Manager"],
    }

    education_field = [
        "Life Sciences",
        "Medical",
        "Marketing",
        "Technical Degree",
        "Human Resources",
        "Other",
    ]

    df = pd.DataFrame()

    df["Age"] = np.random.randint(18, 60, n)
    df["Department"] = np.random.choice(departments, n, p=dept_probs)
    df["JobRole"] = df["Department"].apply(lambda d: np.random.choice(job_roles[d]))
    df["Gender"] = np.random.choice(["Male", "Female"], n, p=[0.6, 0.4])
    df["MaritalStatus"] = np.random.choice(
        ["Single", "Married", "Divorced"], n, p=[0.32, 0.48, 0.20]
    )
    df["EducationField"] = np.random.choice(education_field, n)
    df["Education"] = np.random.randint(1, 6, n)  # 1=Below College ... 5=Doctor

    df["MonthlyIncome"] = np.random.randint(1009, 20000, n)
    df["DailyRate"] = np.random.randint(100, 1500, n)
    df["HourlyRate"] = np.random.randint(30, 100, n)
    df["MonthlyRate"] = np.random.randint(2000, 27000, n)
    df["PercentSalaryHike"] = np.random.randint(11, 25, n)

    df["DistanceFromHome"] = np.random.randint(1, 30, n)
    df["TotalWorkingYears"] = (df["Age"] - np.random.randint(18, 25, n)).clip(lower=0)
    df["YearsAtCompany"] = df["TotalWorkingYears"].apply(
        lambda y: np.random.randint(0, y + 1) if y > 0 else 0
    )
    df["YearsInCurrentRole"] = df["YearsAtCompany"].apply(
        lambda y: np.random.randint(0, y + 1) if y > 0 else 0
    )
    df["YearsSinceLastPromotion"] = df["YearsAtCompany"].apply(
        lambda y: np.random.randint(0, y + 1) if y > 0 else 0
    )
    df["YearsWithCurrManager"] = df["YearsAtCompany"].apply(
        lambda y: np.random.randint(0, y + 1) if y > 0 else 0
    )
    df["NumCompaniesWorked"] = np.random.randint(0, 10, n)
    df["TrainingTimesLastYear"] = np.random.randint(0, 6, n)

    df["JobLevel"] = np.random.randint(1, 6, n)
    df["JobInvolvement"] = np.random.randint(1, 5, n)
    df["JobSatisfaction"] = np.random.randint(1, 5, n)
    df["EnvironmentSatisfaction"] = np.random.randint(1, 5, n)
    df["RelationshipSatisfaction"] = np.random.randint(1, 5, n)
    df["WorkLifeBalance"] = np.random.randint(1, 5, n)
    df["PerformanceRating"] = np.random.choice([3, 4], n, p=[0.85, 0.15])

    df["OverTime"] = np.random.choice(["Yes", "No"], n, p=[0.28, 0.72])
    df["BusinessTravel"] = np.random.choice(
        ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n, p=[0.1, 0.71, 0.19]
    )
    df["StockOptionLevel"] = np.random.randint(0, 4, n)

    # ---- Build a realistic attrition probability from a weighted combination
    # of factors that are well known (from HR literature) to relate to attrition.
    score = np.zeros(n)
    score += (df["OverTime"] == "Yes") * 1.3
    score += (df["JobSatisfaction"] <= 2) * 1.0
    score += (df["EnvironmentSatisfaction"] <= 2) * 0.7
    score += (df["WorkLifeBalance"] <= 2) * 0.8
    score += (df["MonthlyIncome"] < 3500) * 1.1
    score += (df["YearsAtCompany"] <= 1) * 0.9
    score += (df["DistanceFromHome"] > 15) * 0.5
    score += (df["NumCompaniesWorked"] >= 5) * 0.4
    score += (df["Age"] < 25) * 0.6
    score += (df["JobInvolvement"] <= 2) * 0.5
    score += (df["MaritalStatus"] == "Single") * 0.4
    score += (df["StockOptionLevel"] == 0) * 0.3
    score += (df["YearsSinceLastPromotion"] > 5) * 0.4
    score -= (df["JobLevel"] >= 4) * 0.6
    score -= (df["PerformanceRating"] == 4) * 0.2

    # add noise
    score += np.random.normal(0, 0.45, n)

    prob = 1 / (1 + np.exp(-(score - 4.7)))  # sigmoid, shifted so ~16% attrition
    df["Attrition"] = np.where(np.random.rand(n) < prob, "Yes", "No")

    df.insert(0, "EmployeeID", range(1001, 1001 + n))

    return df


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    os.makedirs(out_dir, exist_ok=True)
    df = generate_dataset()
    out_path = os.path.join(out_dir, "employee_attrition.csv")
    df.to_csv(out_path, index=False)
    print(f"Dataset generated: {out_path}")
    print(df["Attrition"].value_counts(normalize=True))
