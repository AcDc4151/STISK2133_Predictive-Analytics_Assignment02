"""SmartBuy: simple local purchase prediction demo.

Run: python smartbuy_deployment_auto_defaults.py
Demo with an actual dataset row: python smartbuy_deployment_auto_defaults.py --sample

Put this script and SmartBuy_Customer_Product_Interactions.csv in the same folder.
Also keep task3_output/best_models.joblib under that folder.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
TARGET = 'purchase'
FIELDS = [
    ('age', 'int', 18, 100),
    ('gender', 'choice', None, None),
    ('income_segment', 'choice', None, None),
    ('preferred_category', 'choice', None, None),
    ('monthly_budget_rm', 'float', 0, None),
    ('average_spending_rm', 'float', 0, None),
    ('previous_purchases', 'int', 0, None),
    ('category_preference_strength', 'float', 0, 1),
    ('product_category', 'choice', None, None),
    ('price_rm', 'float', 0, None),
    ('product_avg_rating', 'float', 0, 5),
    ('product_popularity_score', 'float', 0, 1),
    ('discount_pct', 'int', 0, 100),
    ('product_views_30d', 'int', 0, None),
]


def read_reference(path: Path):
    """Build menus from observed categories and defaults from median/mode."""
    if not path.is_file():
        raise SystemExit(f'Dataset not found: {path}')
    try:
        data = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise SystemExit(f'Could not read dataset: {error}')
    menus, defaults = {}, {}
    for name, kind, lower, upper in FIELDS:
        if name not in data.columns:
            raise SystemExit(f'Dataset is missing required column: {name}')
        if kind == 'choice':
            values = data[name].dropna().astype(str).str.strip()
            values = values[values != '']
            if values.empty:
                raise SystemExit(f'No category values found for {name}')
            menus[name] = sorted(values.unique().tolist())
            defaults[name] = values.mode().iloc[0]
        else:
            numbers = pd.to_numeric(data[name], errors='coerce').dropna()
            numbers = numbers[numbers.map(math.isfinite)]
            if numbers.empty:
                raise SystemExit(f'No numerical values found for {name}')
            median = float(numbers.median())
            defaults[name] = int(round(median)) if kind == 'int' else median
    return data, menus, defaults


def get_input(name, kind, lower, upper, default, menus):
    """Validate input and allow Enter to accept the dataset-derived default."""
    if kind == 'choice':
        choices = menus[name]
        print(f'\n{name} options (from dataset):')
        for index, option in enumerate(choices, 1):
            print(f'  {index}. {option}')
        print('Enter a listed number or name (case-insensitive).')
    else:
        limit = f'{lower} or above' if upper is None else f'{lower} to {upper}'
        print(f'\n{name}: valid range {limit}; default is dataset median')
    while True:
        try:
            raw = input(f'{name} [{default}]: ').strip()
            if not raw:
                return default
            if kind == 'choice':
                if raw.isdigit() and 1 <= int(raw) <= len(choices):
                    return choices[int(raw) - 1]
                for option in choices:
                    if raw.casefold() == option.casefold():
                        return option
                raise ValueError('Choose a category listed above.')
            value = int(raw) if kind == 'int' else float(raw)
            if not math.isfinite(value):
                raise ValueError('Enter a finite number.')
            if value < lower or (upper is not None and value > upper):
                raise ValueError(f'Value must be {lower} or above.' if upper is None
                                 else f'Value must be between {lower} and {upper}.')
            return value
        except ValueError as error:
            print(f'Invalid input: {error} Please try again.')
        except (EOFError, KeyboardInterrupt):
            raise SystemExit('\nInput cancelled.')


def observed_range_warnings(row, data):
    """Warn, rather than reject, numerical values outside observed data ranges."""
    warnings = []
    for name, kind, *_ in FIELDS:
        if kind == 'choice':
            continue
        values = pd.to_numeric(data[name], errors='coerce').dropna()
        if values.empty:
            continue
        low, high = float(values.min()), float(values.max())
        if row[name] < low or row[name] > high:
            warnings.append(f'{name} = {row[name]} outside observed range [{low:g}, {high:g}]')
    return warnings


def main():
    parser = argparse.ArgumentParser(description='SmartBuy single-customer prediction demo')
    parser.add_argument('--dataset', type=Path,
                        default=ROOT / 'SmartBuy_Customer_Product_Interactions.csv')
    parser.add_argument('--model', type=Path,
                        default=ROOT / 'task3_output' / 'best_models.joblib')
    parser.add_argument('--sample', action='store_true',
                        help='Use the first complete real dataset record instead of manual inputs')
    args = parser.parse_args()
    data, menus, defaults = read_reference(args.dataset)
    if not args.model.is_file():
        raise SystemExit(f'Trained model not found: {args.model}\nRun Task 3 first.')
    # Load joblib only from files you created and trust.
    try:
        model = joblib.load(args.model)['Logistic Regression']
    except (OSError, ValueError, KeyError, ImportError) as error:
        raise SystemExit(f'Could not load Logistic Regression model: {error}')

    print('=== SmartBuy Purchase Prediction Demo ===')
    if args.sample:
        columns = [name for name, *_ in FIELDS]
        complete = data.dropna(subset=columns)
        if complete.empty:
            raise SystemExit('No complete example record is available in the dataset.')
        record = complete.iloc[0]
        row = {name: (int(record[name]) if kind == 'int' else
                      float(record[name]) if kind == 'float' else str(record[name]).strip())
               for name, kind, *_ in FIELDS}
        print('Using the first complete dataset record as a functional demonstration.')
        print('Note: this record may have been used during model training; not a generalization test.')
    else:
        print('Defaults: numeric = dataset median; categorical = dataset mode.')
        print('Press Enter to accept the value shown in [brackets].')
        row = {name: get_input(name, kind, lower, upper, defaults[name], menus)
               for name, kind, lower, upper in FIELDS}

    warnings = observed_range_warnings(row, data)
    if warnings:
        print('\nWARNING: Inputs outside observed dataset ranges:')
        for warning in warnings:
            print(' -', warning)
        print('Predictions on unusual inputs may be unreliable.')

    try:
        X = pd.DataFrame([row])
        predicted = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0, 1])
    except (ValueError, KeyError, AttributeError) as error:
        raise SystemExit(f'Prediction failed: {error}')
    print('\n--- Prediction Result ---')
    print('Model: Logistic Regression (Task 3)')
    print(f'Predicted Purchase: {"Yes" if predicted == 1 else "No"}')
    print(f'Estimated Purchase Probability: {probability:.6f}')
    print('This is a model estimate, not a guarantee of purchase.')


if __name__ == '__main__':
    main()
