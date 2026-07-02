"""
train_model.py
----------------
Trains and compares multiple classification models for Employee Attrition
Prediction, tunes the best-performing model with GridSearchCV, evaluates it
thoroughly (confusion matrix, ROC curve, feature importance) and persists
all the artifacts (model, scaler, encoders, feature columns) needed for
inference in the Flask app.

Usage:
    python src/train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from data_preprocessing import full_preprocess_pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "employee_attrition.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
STATIC_IMG_DIR = os.path.join(BASE_DIR, "static", "images")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

RANDOM_STATE = 42


def get_candidate_models():
    """Return a dict of model_name -> (estimator, param_grid) for GridSearchCV."""
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {"C": [0.01, 0.1, 1, 10]},
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "n_estimators": [200, 400],
                "max_depth": [None, 8, 12],
                "min_samples_split": [2, 5],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "n_estimators": [150, 250],
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3],
            },
        ),
        "SVM": (
            SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
            {"C": [0.5, 1, 5], "kernel": ["rbf", "linear"]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [5, 9, 15]},
        ),
    }


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Attrition", "Attrition"],
        yticklabels=["No Attrition", "Attrition"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()


def plot_roc_curve(y_test, y_proba, model_name, auc_score):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_score:.3f})", color="#4f46e5")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, "roc_curve.png"), dpi=150)
    plt.close()


def plot_feature_importance(model, feature_columns, model_name):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return  # model type without a simple importance measure (e.g. SVM-rbf, KNN)

    idx = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(7, 6))
    sns.barplot(x=importances[idx], y=np.array(feature_columns)[idx], color="#4f46e5")
    plt.title(f"Top 15 Feature Importances - {model_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, "feature_importance.png"), dpi=150)
    plt.close()


def plot_model_comparison(all_metrics):
    df = pd.DataFrame(all_metrics).set_index("model")
    df = df[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    plt.figure(figsize=(9, 5))
    df.plot(kind="bar", ax=plt.gca())
    plt.title("Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def main():
    print("=" * 70)
    print("EMPLOYEE ATTRITION PREDICTION - MODEL TRAINING PIPELINE")
    print("=" * 70)

    print("\n[1/5] Loading & preprocessing data ...")
    X, y, encoders, scaler, feature_columns = full_preprocess_pipeline(DATA_PATH)
    print(f"   -> Dataset shape: {X.shape}, Target distribution:\n{y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print("\n[2/5] Training & tuning candidate models with GridSearchCV (5-fold CV, F1-score) ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # sample weights so that models WITHOUT a class_weight param (e.g. GradientBoosting)
    # still pay more attention to the minority (Attrition=Yes) class.
    class_counts = y_train.value_counts()
    weight_for_1 = class_counts[0] / class_counts[1]
    sample_weights = y_train.map({0: 1.0, 1: weight_for_1}).values

    candidates = get_candidate_models()
    all_metrics = []
    fitted_models = {}

    for name, (estimator, param_grid) in candidates.items():
        print(f"   -> Tuning {name} ...")
        grid = GridSearchCV(
            estimator, param_grid, scoring="f1", cv=cv, n_jobs=-1
        )
        if name == "GradientBoosting":
            grid.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            grid.fit(X_train, y_train)
        best_est = grid.best_estimator_
        fitted_models[name] = best_est

        metrics, y_pred, y_proba = evaluate_model(name, best_est, X_test, y_test)
        metrics["best_params"] = grid.best_params_
        all_metrics.append(metrics)
        print(
            f"      best_params={grid.best_params_} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | F1={metrics['f1_score']:.4f}"
        )

    print("\n[3/5] Selecting best model by F1-score (minority class) on held-out test set ...")
    best_row = max(all_metrics, key=lambda m: m["f1_score"])
    best_name = best_row["model"]
    best_model = fitted_models[best_name]
    print(f"   -> BEST MODEL: {best_name}  (ROC-AUC = {best_row['roc_auc']:.4f})")

    y_pred_best = best_model.predict(X_test)
    y_proba_best = best_model.predict_proba(X_test)[:, 1]

    print("\nClassification report for best model:\n")
    print(classification_report(y_test, y_pred_best, target_names=["No Attrition", "Attrition"]))

    print("[4/5] Generating evaluation plots ...")
    plot_confusion_matrix(y_test, y_pred_best, best_name)
    plot_roc_curve(y_test, y_proba_best, best_name, best_row["roc_auc"])
    plot_feature_importance(best_model, feature_columns, best_name)
    plot_model_comparison(all_metrics)

    print("[5/5] Saving model artifacts to /models ...")
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    joblib.dump(feature_columns, os.path.join(MODEL_DIR, "feature_columns.pkl"))

    with open(os.path.join(MODEL_DIR, "model_info.json"), "w") as f:
        json.dump(
            {
                "best_model_name": best_name,
                "metrics": {k: v for k, v in best_row.items() if k != "best_params"},
                "best_params": best_row["best_params"],
                "all_models_metrics": all_metrics,
            },
            f,
            indent=2,
            default=str,
        )

    print("\nDone! Artifacts saved in:", MODEL_DIR)
    print("Plots saved in:", STATIC_IMG_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
