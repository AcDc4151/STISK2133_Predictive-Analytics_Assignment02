"""Task 2: preprocess SmartBuy data and create a chronological train/test split.

Run:
    python task2_preprocessing.py

Optional:
    python task2_preprocessing.py --csv "path/to/SmartBuy_Customer_Product_Interactions.csv"

The preprocessing steps are fitted on the training data only to avoid leakage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_CSV = Path(__file__).resolve().parent / "SmartBuy_Customer_Product_Interactions.csv"
TARGET = "purchase"
DATE_COLUMN = "interaction_date"
EXCLUDED_FEATURES = {"customer_id", "product_id", "product_name", DATE_COLUMN}
TEST_SIZE = 0.20


def make_one_hot_encoder() -> OneHotEncoder:
    """Support both current and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SmartBuy features using a chronological split.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to the input CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "task2_output",
        help="Folder for processed train/test files and preprocessing objects",
    )
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="Approximate fraction of latest dates used for testing")
    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")

    df = pd.read_csv(args.csv)
    required = {TARGET, DATE_COLUMN}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Required columns are missing: {sorted(missing_columns)}")

    # Parse the supplied day-first dates consistently, including mixed strings.
    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        dayfirst=True,
        format="mixed",
        errors="coerce",
    )
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    # A target or date is required to place a row in a supervised time split.
    before = len(df)
    df = df.dropna(subset=[TARGET, DATE_COLUMN]).copy()
    dropped_invalid = before - len(df)

    # Remove exact duplicate rows before splitting.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    df[TARGET] = df[TARGET].astype(int)

    target_values = set(df[TARGET].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Expected binary purchase values 0/1; found {sorted(target_values)}")

    # Keep whole dates together: all rows on the test start date belong to test.
    ordered_dates = df[DATE_COLUMN].sort_values().reset_index(drop=True)
    split_position = int(len(ordered_dates) * (1 - args.test_size))
    split_position = min(max(split_position, 1), len(ordered_dates) - 1)
    test_start_date = ordered_dates.iloc[split_position]

    train_df = df.loc[df[DATE_COLUMN] < test_start_date].copy()
    test_df = df.loc[df[DATE_COLUMN] >= test_start_date].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("The chronological split produced an empty train or test set.")
    if train_df[DATE_COLUMN].max() >= test_df[DATE_COLUMN].min():
        raise ValueError("Chronological split failed: train dates overlap test dates.")

    excluded = EXCLUDED_FEATURES | {TARGET}
    feature_columns = [column for column in df.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("No predictive features remain after excluding IDs, date, and target.")

    X_train = train_df[feature_columns].copy()
    X_test = test_df[feature_columns].copy()
    y_train = train_df[TARGET].copy()
    y_test = test_df[TARGET].copy()

    # Missing Value Handling
    numeric_columns = [
        column for column in feature_columns
        if pd.api.types.is_numeric_dtype(df[column])
    ]

    categorical_columns = [
        column for column in feature_columns
        if column not in numeric_columns
    ]

    # Numerical Attributes: Median Imputation
    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    # Categorical Attributes: Most Frequent Imputation
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", make_one_hot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )

    # Fit imputers, scaling, and encoding on train only; reuse those learned
    # transformations unchanged on the later-date test data.
    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    transformed_features = preprocessor.get_feature_names_out()

    train_processed = pd.DataFrame(
        np.asarray(X_train_array),
        columns=transformed_features,
        index=X_train.index,
    )
    test_processed = pd.DataFrame(
        np.asarray(X_test_array),
        columns=transformed_features,
        index=X_test.index,
    )
    train_processed[TARGET] = y_train.to_numpy()
    test_processed[TARGET] = y_test.to_numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    train_path = args.out / "train_processed.csv"
    test_path = args.out / "test_processed.csv"
    train_processed.to_csv(train_path, index=False)
    test_processed.to_csv(test_path, index=False)
    train_raw = X_train.copy()
    test_raw = X_test.copy()
    train_raw[TARGET] = y_train.to_numpy()
    test_raw[TARGET] = y_test.to_numpy()
    train_raw.to_csv(args.out / "train_raw.csv", index=False)
    test_raw.to_csv(args.out / "test_raw.csv", index=False)
    joblib.dump(preprocessor, args.out / "preprocessor.joblib")

    metadata = {
        "source_csv": str(args.csv.resolve()),
        "target": TARGET,
        "date_column_used_only_for_split": DATE_COLUMN,
        "excluded_from_predictors": sorted(EXCLUDED_FEATURES),
        "predictor_columns_before_encoding": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "encoded_feature_names": transformed_features.tolist(),
        "test_size_requested": args.test_size,
        "test_start_date": str(test_start_date.date()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_date_start": str(train_df[DATE_COLUMN].min().date()),
        "train_date_end": str(train_df[DATE_COLUMN].max().date()),
        "test_date_start": str(test_df[DATE_COLUMN].min().date()),
        "test_date_end": str(test_df[DATE_COLUMN].max().date()),
        "dropped_rows_with_missing_target_or_date": int(dropped_invalid),
        "removed_exact_duplicate_rows": duplicate_count,
        "train_target_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_target_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
    }
    metadata_path = args.out / "preprocessing_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Input rows after cleaning: {len(df):,}")
    print(f"Training rows: {len(train_df):,} ({train_df[DATE_COLUMN].min().date()} to {train_df[DATE_COLUMN].max().date()})")
    print(f"Testing rows: {len(test_df):,} ({test_df[DATE_COLUMN].min().date()} to {test_df[DATE_COLUMN].max().date()})")
    print(f"Predictors before encoding: {len(feature_columns)}")
    print(f"Encoded predictors: {len(transformed_features)}")
    print(f"Excluded from predictors: {', '.join(sorted(EXCLUDED_FEATURES))}")
    print(f"Saved processed files and fitted preprocessor to: {args.out.resolve()}")


if __name__ == "__main__":
    main()