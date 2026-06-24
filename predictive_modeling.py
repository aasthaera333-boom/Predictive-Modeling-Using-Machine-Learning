"""
Predictive Modeling Using Machine Learning
============================================
Goal: Predict Titanic passenger survival (binary classification)
using Logistic Regression, Decision Tree, and Random Forest.

Pipeline:
1. Load & explore data
2. Clean & preprocess (handle missing values, encode categoricals)
3. Split into train/test sets
4. Train three models
5. Evaluate accuracy, precision, recall, F1
6. Visualize results with confusion matrices and ROC curves

Dataset: Titanic (built into seaborn, also widely available on Kaggle)
Run with: python3 predictive_modeling.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading data")
print("=" * 60)

df = sns.load_dataset("titanic")  # swap this with pd.read_csv("your_file.csv")
print(f"Dataset shape: {df.shape}")
print(df.head())
print("\nMissing values per column:\n", df.isnull().sum()[df.isnull().sum() > 0])

# ----------------------------------------------------------------------
# 2. CLEAN & PREPROCESS
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Preprocessing")
print("=" * 60)

# Keep a focused, interpretable set of features
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
target = "survived"

data = df[features + [target]].copy()

# Fill missing numeric values with the median (robust to outliers)
data["age"] = data["age"].fillna(data["age"].median())
data["fare"] = data["fare"].fillna(data["fare"].median())

# Fill missing categorical values with the mode
data["embarked"] = data["embarked"].fillna(data["embarked"].mode()[0])

# Encode categorical variables as numbers
le_sex = LabelEncoder()
data["sex"] = le_sex.fit_transform(data["sex"])  # male=1, female=0 (alphabetical)

le_embarked = LabelEncoder()
data["embarked"] = le_embarked.fit_transform(data["embarked"])

print("Cleaned data preview:")
print(data.head())
print(f"\nAny remaining missing values? {data.isnull().sum().sum()}")

X = data[features]
y = data[target]

# ----------------------------------------------------------------------
# 3. TRAIN/TEST SPLIT
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Train/test split")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]} rows")
print(f"Test set:     {X_test.shape[0]} rows")

# ----------------------------------------------------------------------
# 4. TRAIN MODELS
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Training models")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # probability of "survived"

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    print(f"\n--- {name} ---")
    print(f"Accuracy:  {results[name]['accuracy']:.3f}")
    print(f"Precision: {results[name]['precision']:.3f}")
    print(f"Recall:    {results[name]['recall']:.3f}")
    print(f"F1 Score:  {results[name]['f1']:.3f}")

# ----------------------------------------------------------------------
# 5. SUMMARY TABLE
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Model comparison summary")
print("=" * 60)

summary = pd.DataFrame({
    name: {
        "Accuracy": res["accuracy"],
        "Precision": res["precision"],
        "Recall": res["recall"],
        "F1 Score": res["f1"],
    }
    for name, res in results.items()
}).T.round(3)

print(summary)

# ----------------------------------------------------------------------
# 6. VISUALIZE: Confusion Matrices + ROC Curves
# ----------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: Generating visualizations")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Top row: Confusion matrices
for i, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0, i],
        xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"]
    )
    axes[0, i].set_title(f"{name}\nConfusion Matrix")
    axes[0, i].set_xlabel("Predicted")
    axes[0, i].set_ylabel("Actual")

# Bottom row: individual ROC curves (one per model) + combined comparison in last slot
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
for i, (name, res) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    roc_auc = auc(fpr, tpr)
    axes[1, i].plot(fpr, tpr, color=colors[i], lw=2, label=f"AUC = {roc_auc:.3f}")
    axes[1, i].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1, i].set_title(f"{name}\nROC Curve")
    axes[1, i].set_xlabel("False Positive Rate")
    axes[1, i].set_ylabel("True Positive Rate")
    axes[1, i].legend(loc="lower right")

plt.tight_layout()
plt.savefig("model_evaluation.png", dpi=150)
print("Saved: model_evaluation.png")

# Combined ROC comparison chart (all models on one plot)
plt.figure(figsize=(7, 6))
for i, (name, res) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=colors[i], lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison — All Models")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_comparison.png", dpi=150)
print("Saved: roc_comparison.png")

# Feature importance (Random Forest only — interpretable bonus visualization)
rf_model = results["Random Forest"]["model"]
importance = pd.Series(rf_model.feature_importances_, index=features).sort_values()

plt.figure(figsize=(7, 5))
importance.plot(kind="barh", color="#2ca02c")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("Saved: feature_importance.png")

# ----------------------------------------------------------------------
# 7. DETAILED CLASSIFICATION REPORT (best model)
# ----------------------------------------------------------------------
best_model_name = summary["Accuracy"].idxmax()
print(f"\n{'=' * 60}")
print(f"Best model by accuracy: {best_model_name}")
print("=" * 60)
print(classification_report(y_test, results[best_model_name]["y_pred"], target_names=["Died", "Survived"]))
