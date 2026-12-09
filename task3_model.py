"""Task 3: individual model experiments for SmartBuy purchase prediction.

Run Task 2 first, then run:
    python task3_models.py

Inputs:
    task2_output/train_raw.csv
    task2_output/test_raw.csv

Outputs are saved under task3_output/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "purchase"
DEFAULT_INPUT = Path(__file__).resolve().parent / "task2_output"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "task3_output"


def get_score_values(model, X: pd.DataFrame) -> np.ndarray:
    """Return a continuous score for ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def make_one_hot_encoder() -> OneHotEncoder:
    """Support both current and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 3 classifier and hyperparameter experiments.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder containing Task 2 train/test CSV files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Folder for Task 3 results")
    parser.add_argument("--show", action="store_true", help="Display the confusion-matrix figure after saving it")
    args = parser.parse_args()

    train_path = args.input / "train_raw.csv"
    test_path = args.input / "test_raw.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Task 2 outputs not found in {args.input}. Run task2_preprocessing.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    if TARGET not in train_df or TARGET not in test_df:
        raise ValueError(f"Both Task 2 raw split files must contain the target column '{TARGET}'.")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and testing files have different predictor columns.")
    if y_train.nunique() < 2:
        raise ValueError("Training target must contain both purchase classes (0 and 1).")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    numeric_columns = [column for column in X_train if pd.api.types.is_numeric_dtype(X_train[column])]
    categorical_columns = [column for column in X_train if column not in numeric_columns]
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
    scorers = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    experiments = {
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=1, class_weight=None),
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 20, None],
            },
        ),
        "SVM": (
            SVC(),
            {
                "C": [0.1, 1, 10],
                "kernel": ["linear", "rbf"],
            },
        ),
        "KNN": (
            KNeighborsClassifier(n_jobs=1),
            {
                "n_neighbors": [3, 5, 7, 9],
                "weights": ["uniform", "distance"],
            },
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, random_state=42),
            {
                "C": [0.1, 1, 10],
                "solver": ["lbfgs", "liblinear"],
            },
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    all_cv_results = []
    comparison_rows = []
    confusion_rows = []
    fitted_models = {}
    matrices = {}

    for model_name, (estimator, param_grid) in experiments.items():
        print(f"Running {model_name} hyperparameter search...")
        pipeline = Pipeline([("preprocess", preprocessor), ("classifier", estimator)])
        pipeline_grid = {f"classifier__{key}": values for key, values in param_grid.items()}
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=pipeline_grid,
            scoring=scorers,
            refit="accuracy",
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
            verbose=0,
        )
        search.fit(X_train, y_train)

        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.insert(0, "model", model_name)
        all_cv_results.append(cv_results)

        best_model = search.best_estimator_
        predictions = best_model.predict(X_test)
        score_values = get_score_values(best_model, X_test)
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        matrices[model_name] = matrix
        fitted_models[model_name] = best_model

        readable_params = {key.removeprefix("classifier__"): value for key, value in search.best_params_.items()}
        comparison_rows.append(
            {
                "model": model_name,
                "cv_best_accuracy": search.best_score_,
                "test_accuracy": accuracy_score(y_test, predictions),
                "test_balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                "test_precision": precision_score(y_test, predictions, zero_division=0),
                "test_recall": recall_score(y_test, predictions, zero_division=0),
                "test_f1": f1_score(y_test, predictions, zero_division=0),
                "test_roc_auc": roc_auc_score(y_test, score_values),
                "best_parameters": str(readable_params),
            }
        )
        confusion_rows.append(
            {
                "model": model_name,
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            }
        )
        print(f"  Best CV accuracy: {search.best_score_:.4f}; parameters: {readable_params}")

    cv_table = pd.concat(all_cv_results, ignore_index=True)
    comparison = pd.DataFrame(comparison_rows).sort_values("test_accuracy", ascending=False)
    confusion_table = pd.DataFrame(confusion_rows)

    cv_path = args.out / "hyperparameter_experiments.csv"
    comparison_path = args.out / "model_comparison.csv"
    confusion_path = args.out / "confusion_matrices.csv"
    models_path = args.out / "best_models.joblib"
    figure_path = args.out / "confusion_matrices.png"

    cv_table.to_csv(cv_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    confusion_table.to_csv(confusion_path, index=False)
    joblib.dump(fitted_models, models_path)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (model_name, matrix) in zip(axes.flat, matrices.items()):
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        threshold = matrix.max() / 2 if matrix.max() else 0
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:,}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, col] > threshold else "#17324d",
                    fontsize=12,
                )
    fig.suptitle("Task 3: Test-set confusion matrices", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    print("\nTest-set model comparison:")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved hyperparameter results: {cv_path.resolve()}")
    print(f"Saved comparison table: {comparison_path.resolve()}")
    print(f"Saved confusion-matrix counts: {confusion_path.resolve()}")
    print(f"Saved confusion-matrix figure: {figure_path.resolve()}")
    print(f"Saved best fitted models: {models_path.resolve()}")


if __name__ == "__main__":
    main()