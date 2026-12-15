"""Task 4: Stacking Ensemble experiments for SmartBuy purchase prediction.

Run Task 2 first, then Task 3, then:
    python task4_stacking.py

Task 2 inputs:
    task2_output/train_raw.csv
    task2_output/test_raw.csv

Task 3 input:
    task3_output/model_comparison.csv

The required experiment uses Random Forest, SVM and KNN as base learners,
with Logistic Regression as the meta-learner. Additional configurations
vary the base learners and meta-learner as required by the assignment.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


# Define the target variable and the locations of the Task 2, Task 3 and Task 4 files.
TARGET = "purchase"
DEFAULT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = DEFAULT_ROOT / "task2_output"
DEFAULT_TASK3_RESULTS = DEFAULT_ROOT / "task3_output" / "model_comparison.csv"
DEFAULT_OUTPUT = DEFAULT_ROOT / "task4_output"

# Fallbacks are the Task 3 best settings provided for this assignment.
# If Task 3's model_comparison.csv exists, its settings take precedence.
# Best Task 3 parameter settings used if no comparison file is available.
FALLBACK_PARAMS = {
    "Random Forest": {"n_estimators": 100, "max_depth": 10},
    "SVM": {"C": 1, "kernel": "rbf"},
    "KNN": {"n_neighbors": 9, "weights": "uniform"},
    "Logistic Regression": {"C": 1, "solver": "liblinear"},
}

# The LR row is used only if the Task 3 comparison CSV is not available.
# Rounded baseline values are retained for reference, not as verified results.
FALLBACK_LR_METRICS = {
    "model": "Logistic Regression (Task 3)",
    "accuracy": 0.687,
    "precision": 0.690,
    "recall": 0.963,
    "f1": 0.804,
    "roc_auc": 0.639,
}


def make_one_hot_encoder() -> OneHotEncoder:
    """Support current and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# Read the actual best hyperparameters from the Task 3 comparison table.
def get_task3_parameters(path: Path) -> tuple[dict[str, dict], pd.DataFrame | None]:
    """Read Task 3's best settings and optional individual-model metrics."""
    params = {name: values.copy() for name, values in FALLBACK_PARAMS.items()}
    if not path.exists():
        return params, None

    results = pd.read_csv(path)
    if "model" not in results.columns:
        return params, results

    if "best_parameters" in results.columns:
        for model_name in params:
            rows = results.loc[results["model"].astype(str).str.casefold() == model_name.casefold()]
            if rows.empty or pd.isna(rows.iloc[0]["best_parameters"]):
                continue
            try:
                parsed = ast.literal_eval(str(rows.iloc[0]["best_parameters"]))
            except (ValueError, SyntaxError):
                continue
            if isinstance(parsed, dict):
                params[model_name].update(parsed)
    return params, results


def metric_value(row: pd.Series, canonical: str) -> float:
    """Read a metric from common Task 3 CSV column names."""
    candidates = {
        "accuracy": ["test_accuracy", "accuracy"],
        "precision": ["test_precision", "precision"],
        "recall": ["test_recall", "recall"],
        "f1": ["test_f1", "f1_score", "f1"],
        "roc_auc": ["test_roc_auc", "roc_auc", "auc"],
    }[canonical]
    normalized = {str(column).casefold(): column for column in row.index}
    for candidate in candidates:
        column = normalized.get(candidate.casefold())
        if column is not None and pd.notna(row[column]):
            return float(row[column])
    return float("nan")


def get_score_values(model, X: pd.DataFrame) -> np.ndarray:
    """Return a continuous score for ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# Build an independent preprocessing and classification pipeline for each base learner.
def make_base_pipeline(name: str, params: dict, preprocessor: ColumnTransformer) -> Pipeline:
    """Create one base learner with Task 3's selected hyperparameters."""
    if name == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=params.get("max_depth", 10),
            random_state=42,
            n_jobs=1,
        )
    elif name == "SVM":
        classifier = SVC(
            C=float(params.get("C", 1)),
            kernel=str(params.get("kernel", "rbf")),
            probability=True,
            random_state=42,
        )
    elif name == "KNN":
        classifier = KNeighborsClassifier(
            n_neighbors=int(params.get("n_neighbors", 9)),
            weights=str(params.get("weights", "uniform")),
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unsupported base learner: {name}")

    return Pipeline([
        ("preprocess", clone(preprocessor)),
        ("classifier", classifier),
    ])


# Extract individual-model test metrics for comparison with stacking.
def build_task3_baseline(task3_results: pd.DataFrame | None) -> pd.DataFrame:
    """Return Task 3 individual-model results for comparison."""
    if task3_results is None or "model" not in task3_results.columns:
        return pd.DataFrame([FALLBACK_LR_METRICS])

    rows = []
    for _, row in task3_results.iterrows():
        rows.append({
            "model": f"{row['model']} (Task 3)",
            "accuracy": metric_value(row, "accuracy"),
            "precision": metric_value(row, "precision"),
            "recall": metric_value(row, "recall"),
            "f1": metric_value(row, "f1"),
            "roc_auc": metric_value(row, "roc_auc"),
        })
    baseline = pd.DataFrame(rows)
    if baseline.empty:
        baseline = pd.DataFrame([FALLBACK_LR_METRICS])
    return baseline


# Main workflow: load data, train stacking variants, evaluate and export results.
def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 4 Stacking Ensemble experiments.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder containing Task 2 raw train/test CSV files")
    parser.add_argument("--task3-results", type=Path, default=DEFAULT_TASK3_RESULTS, help="Task 3 model_comparison.csv path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Folder for Task 4 outputs")
    parser.add_argument("--show", action="store_true", help="Display the confusion-matrix figure after saving")
    args = parser.parse_args()

    # STEP 1: Reuse the chronological train/test split created in Task 2.
    train_path = args.input / "train_raw.csv"
    test_path = args.input / "test_raw.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Task 2 raw split files were not found in {args.input}. Run task2_preprocessing.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    if TARGET not in train_df.columns or TARGET not in test_df.columns:
        raise ValueError(f"Both Task 2 files must include the '{TARGET}' column.")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Task 2 train/test files have different feature columns.")
    if y_train.nunique() < 2:
        raise ValueError("Training data must contain both purchase classes.")
    if y_test.nunique() < 2:
        raise ValueError("Test data must contain both purchase classes to calculate ROC-AUC.")

    # STEP 2: Load the best RF, SVM, KNN and LR settings from Task 3.
    if not args.task3_results.is_file():
        raise FileNotFoundError("Task 3 model_comparison.csv is required for a valid comparison.")
    task3_params, task3_results = get_task3_parameters(args.task3_results)
    print("Task 3 base/meta parameters:")
    for model_name, params in task3_params.items():
        print(f"  {model_name}: {params}")
    if not args.task3_results.exists():
        print("Task 3 comparison CSV not found; using the supplied parameter and LR metric fallbacks.")

    # STEP 3: Prepare fold-specific preprocessing to prevent validation leakage.
    # Preprocessing is inside each base estimator so every OOF fold fits
    # imputers, encoders, and scalers using only that fold's training rows.
    numeric_columns = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    categorical_columns = [c for c in X_train.columns if c not in numeric_columns]
    transformers = []
    if numeric_columns:
        transformers.append((
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            numeric_columns,
        ))
    if categorical_columns:
        transformers.append((
            "categorical",
            Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("one_hot", make_one_hot_encoder())]),
            categorical_columns,
        ))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    lr_params = task3_params["Logistic Regression"]
    # STEP 4: Define Logistic Regression as the required meta-learner.
    lr_meta = LogisticRegression(
        C=float(lr_params.get("C", 1)),
        solver=str(lr_params.get("solver", "liblinear")),
        max_iter=3000,
        random_state=42,
    )
    # Define an alternative Random Forest meta-learner for comparison.
    rf_meta = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1)

    # Required architecture first, followed by variations in base/meta choices.
    # STEP 5: Test the required architecture and three alternative configurations.
    # CONFIG 1: RF + SVM + KNN base learners; Logistic Regression meta-learner.
    # CONFIG 2: RF + SVM base learners; Logistic Regression meta-learner.
    # CONFIG 3: RF + KNN base learners; Logistic Regression meta-learner.
    # CONFIG 4: RF + SVM + KNN base learners; Random Forest meta-learner.
    configurations = [
        {
            "name": "Required RF+SVM+KNN -> Logistic Regression",
            "base_learners": ["Random Forest", "SVM", "KNN"],
            "meta_learner": "Logistic Regression",
            "meta_estimator": lr_meta,
        },
        {
            "name": "RF+SVM -> Logistic Regression",
            "base_learners": ["Random Forest", "SVM"],
            "meta_learner": "Logistic Regression",
            "meta_estimator": clone(lr_meta),
        },
        {
            "name": "RF+KNN -> Logistic Regression",
            "base_learners": ["Random Forest", "KNN"],
            "meta_learner": "Logistic Regression",
            "meta_estimator": clone(lr_meta),
        },
        {
            "name": "RF+SVM+KNN -> Random Forest",
            "base_learners": ["Random Forest", "SVM", "KNN"],
            "meta_learner": "Random Forest",
            "meta_estimator": rf_meta,
        },
    ]

    # STEP 6: Generate out-of-fold base-model predictions using five folds.
    # These folds are stratified but do not preserve chronological order.
    oof_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    args.out.mkdir(parents=True, exist_ok=True)
    experiment_rows = []
    confusion_rows = []
    matrices = {}
    fitted_models = {}
    prediction_tables = []

    # STEP 7: Fit each stacking architecture on the Task 2 training set.
    for config in configurations:
        print(f"Training stacking configuration: {config['name']}")
        estimators = [
            (
                name.lower().replace(" ", "_"),
                make_base_pipeline(name, task3_params[name], preprocessor),
            )
            for name in config["base_learners"]
        ]
        # The meta-learner combines base-model probability predictions.
        stack = StackingClassifier(
            estimators=estimators,
            final_estimator=clone(config["meta_estimator"]),
            cv=oof_cv,
            stack_method="predict_proba",
            passthrough=False,
            n_jobs=-1,
        )
        stack.fit(X_train, y_train)

        # STEP 8: Evaluate predictions on the held-out Task 2 test set.
        predictions = stack.predict(X_test)
        scores = get_score_values(stack, X_test)
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        matrices[config["name"]] = matrix
        fitted_models[config["name"]] = stack

        # Record accuracy, balanced accuracy, precision, recall, F1 and ROC-AUC.
        experiment_rows.append({
            "model": config["name"],
            "base_learners": ", ".join(config["base_learners"]),
            "meta_learner": config["meta_learner"],
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores),
        })
        confusion_rows.append({
            "model": config["name"],
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        })
        prediction_tables.append(pd.DataFrame({
            "model": config["name"],
            "actual_purchase": y_test.to_numpy(),
            "predicted_purchase": predictions,
            "predicted_purchase_probability": scores,
        }))

    # STEP 9: Compare stacking variants against the Task 3 individual models.
    stacking_results = pd.DataFrame(experiment_rows)
    task3_baseline = build_task3_baseline(task3_results)
    combined = pd.concat(
        [
            task3_baseline,
            stacking_results.rename(columns={
                "balanced_accuracy": "balanced_accuracy",
            })[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]],
        ],
        ignore_index=True,
        sort=False,
    )
    comparison = pd.DataFrame(confusion_rows)
    predictions_all = pd.concat(prediction_tables, ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    stacking_path = args.out / "stacking_experiments.csv"
    comparison_path = args.out / "comparison_with_task3.csv"
    confusion_path = args.out / "confusion_matrices.csv"
    predictions_path = args.out / "stacking_test_predictions.csv"
    models_path = args.out / "stacking_models.joblib"
    figure_path = args.out / "stacking_confusion_matrices.png"

    # STEP 10: Save metrics, confusion counts, test predictions and trained models.
    stacking_results.to_csv(stacking_path, index=False)
    combined.to_csv(comparison_path, index=False)
    comparison.to_csv(confusion_path, index=False)
    predictions_all.to_csv(predictions_path, index=False)
    joblib.dump(fitted_models, models_path)

    # STEP 11: Visualize the confusion matrix of each stacking configuration.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (model_name, matrix) in zip(axes.flat, matrices.items()):
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(model_name, fontsize=10)
        ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        threshold = matrix.max() / 2 if matrix.max() else 0
        for row in range(2):
            for col in range(2):
                ax.text(
                    col, row, f"{matrix[row, col]:,}",
                    ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "#17324d",
                    fontsize=12,
                )
    fig.suptitle("Task 4: Stacking test-set confusion matrices", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    # STEP 12: Print the performance summaries and output file locations.
    print("\nStacking experiment results:")
    print(stacking_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTask 3 individual models and Task 4 stacking comparison:")
    print(combined.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved Stacking results: {stacking_path.resolve()}")
    print(f"Saved Task 3 comparison: {comparison_path.resolve()}")
    print(f"Saved confusion-matrix counts: {confusion_path.resolve()}")
    print(f"Saved confusion-matrix figure: {figure_path.resolve()}")
    print(f"Saved test predictions: {predictions_path.resolve()}")
    print(f"Saved trained stacking models: {models_path.resolve()}")


if __name__ == "__main__":
    main()
