import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ==================================================
# 1. Project paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())


# ==================================================
# 3. Validate expected columns
# ==================================================

expected_columns = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
    "label",
]

missing_columns = [col for col in expected_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"The dataset is missing these columns: {missing_columns}")

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nCrop class distribution:")
print(df["label"].value_counts())


# ==================================================
# 4. Separate features and target
# ==================================================

X = df.drop("label", axis=1)
y = df["label"]

feature_names = X.columns.tolist()
crop_labels = sorted(y.unique().tolist())

print(f"\nNumber of features: {len(feature_names)}")
print(f"Number of crop classes: {len(crop_labels)}")


# ==================================================
# 5. Train/test split
# ==================================================
# We keep a final hold-out test set for final evaluation.
# stratify=y keeps the crop class distribution balanced in train and test.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


# ==================================================
# 6. Define models for comparison
# ==================================================
# Dummy Baseline:
# This model always predicts the most frequent crop.
# It gives us a "stupid model" score to compare against.
#
# Logistic Regression:
# Uses scaling because linear models are sensitive to feature scale.
#
# Decision Tree:
# A simple interpretable tree-based model.
#
# Random Forest:
# A stronger ensemble model made of many decision trees.

models = {
    "Dummy Baseline": DummyClassifier(
        strategy="most_frequent",
        random_state=42,
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, random_state=42)),
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=8,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=None,
    ),
}


# ==================================================
# 7. Cross-validation setup
# ==================================================
# StratifiedKFold keeps each fold balanced across crop classes.

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
}


# ==================================================
# 8. Compare models using cross-validation
# ==================================================

comparison_results = []

print("\nModel comparison using 5-fold cross-validation:")

for model_name, model in models.items():
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )

    accuracy_mean = cv_results["test_accuracy"].mean()
    accuracy_std = cv_results["test_accuracy"].std()

    macro_f1_mean = cv_results["test_macro_f1"].mean()
    macro_f1_std = cv_results["test_macro_f1"].std()

    comparison_results.append({
        "model": model_name,
        "cv_accuracy_mean": accuracy_mean,
        "cv_accuracy_std": accuracy_std,
        "cv_macro_f1_mean": macro_f1_mean,
        "cv_macro_f1_std": macro_f1_std,
    })

    print(
        f"{model_name}: "
        f"Accuracy={accuracy_mean:.4f} (+/- {accuracy_std:.4f}), "
        f"Macro F1={macro_f1_mean:.4f} (+/- {macro_f1_std:.4f})"
    )


comparison_df = pd.DataFrame(comparison_results)
comparison_df = comparison_df.sort_values(
    by="cv_macro_f1_mean",
    ascending=False,
)

comparison_csv_path = OUTPUT_DIR / "model_comparison.csv"
comparison_df.to_csv(comparison_csv_path, index=False)

print(f"\nModel comparison saved to: {comparison_csv_path}")


# ==================================================
# 9. Save model comparison chart
# ==================================================

chart_df = comparison_df.sort_values(by="cv_macro_f1_mean", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(chart_df["model"], chart_df["cv_macro_f1_mean"])
plt.xlabel("Mean Cross-Validated Macro F1 Score")
plt.ylabel("Model")
plt.title("Model Comparison - 5-Fold Cross-Validation")
plt.tight_layout()

comparison_chart_path = OUTPUT_DIR / "model_comparison.png"
plt.savefig(comparison_chart_path, dpi=300)
plt.close()

print(f"Model comparison chart saved to: {comparison_chart_path}")


# ==================================================
# 10. Select and train final model
# ==================================================
# We choose Random Forest because it performs strongly on tabular data
# and gives feature importance values that are useful for explanation.

final_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    max_depth=None,
)

final_model.fit(X_train, y_train)


# ==================================================
# 11. Final evaluation on hold-out test set
# ==================================================

y_train_pred = final_model.predict(X_train)
y_test_pred = final_model.predict(X_test)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

train_macro_f1 = f1_score(y_train, y_train_pred, average="macro")
test_macro_f1 = f1_score(y_test, y_test_pred, average="macro")

print("\nFinal Model: Random Forest")
print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Training Macro F1: {train_macro_f1:.4f}")
print(f"Test Macro F1: {test_macro_f1:.4f}")


# ==================================================
# 12. Classification report
# ==================================================

report_dict = classification_report(
    y_test,
    y_test_pred,
    output_dict=True,
)

report_df = pd.DataFrame(report_dict).transpose()

classification_report_path = OUTPUT_DIR / "classification_report.csv"
report_df.to_csv(classification_report_path)

print(f"\nClassification report saved to: {classification_report_path}")
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))


# ==================================================
# 13. Labelled confusion matrix
# ==================================================

cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=crop_labels,
)

plt.figure(figsize=(14, 12))
plt.imshow(cm)
plt.title("Confusion Matrix - Crop Recommendation Model")
plt.xlabel("Predicted Crop")
plt.ylabel("Actual Crop")
plt.xticks(range(len(crop_labels)), crop_labels, rotation=90)
plt.yticks(range(len(crop_labels)), crop_labels)
plt.colorbar()

for i in range(len(crop_labels)):
    for j in range(len(crop_labels)):
        value = cm[i, j]
        if value != 0:
            plt.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
            )

plt.tight_layout()

confusion_matrix_path = OUTPUT_DIR / "confusion_matrix.png"
plt.savefig(confusion_matrix_path, dpi=300)
plt.close()

print(f"\nConfusion matrix saved to: {confusion_matrix_path}")


# ==================================================
# 14. Feature importance
# ==================================================

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": final_model.feature_importances_,
}).sort_values(by="importance", ascending=False)

feature_importance_path = OUTPUT_DIR / "feature_importance.csv"
feature_importance.to_csv(feature_importance_path, index=False)

print(f"\nFeature importance saved to: {feature_importance_path}")
print("\nFeature Importance:")
print(feature_importance)


# ==================================================
# 15. Save metrics summary
# ==================================================

best_cv_row = comparison_df.iloc[0]

metrics = {
    "selected_model": "Random Forest",
    "best_cross_validated_model": best_cv_row["model"],
    "best_cv_accuracy_mean": float(best_cv_row["cv_accuracy_mean"]),
    "best_cv_accuracy_std": float(best_cv_row["cv_accuracy_std"]),
    "best_cv_macro_f1_mean": float(best_cv_row["cv_macro_f1_mean"]),
    "best_cv_macro_f1_std": float(best_cv_row["cv_macro_f1_std"]),
    "train_accuracy": float(train_accuracy),
    "test_accuracy": float(test_accuracy),
    "train_macro_f1": float(train_macro_f1),
    "test_macro_f1": float(test_macro_f1),
    "number_of_features": len(feature_names),
    "number_of_classes": len(crop_labels),
}

metrics_path = OUTPUT_DIR / "metrics.json"

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\nMetrics summary saved to: {metrics_path}")


# ==================================================
# 16. Save model bundle for Streamlit app
# ==================================================

model_bundle = {
    "model": final_model,
    "features": feature_names,
    "accuracy": test_accuracy,
    "macro_f1": test_macro_f1,
    "feature_importance": feature_importance,
    "feature_ranges": {
        column: {
            "min": float(df[column].min()),
            "max": float(df[column].max()),
            "mean": float(df[column].mean()),
        }
        for column in feature_names
    },
    "crop_labels": crop_labels,
    "model_comparison": comparison_df,
    "metrics": metrics,
}

model_path = MODEL_DIR / "crop_model.joblib"

joblib.dump(model_bundle, model_path)

print(f"\nModel saved successfully to: {model_path}")
print("\nAll evaluation outputs saved in the outputs/ folder.")