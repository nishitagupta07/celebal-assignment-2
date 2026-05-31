# Tesla Deliveries Forecasting - Week 2

This project builds a machine learning pipeline to predict Tesla vehicle deliveries using the provided `2015-2025` dataset. The main training script performs feature engineering, trains a gradient-boosting regressor, and generates a Kaggle-style submission file for the future period.

## Overview

The workflow is designed for a tabular time-series forecasting task where the goal is to predict `Estimated_Deliveries`.

Key parts of the solution:

- Automatic dataset discovery from the current directory, command-line argument, or `TESLA_DATASET_PATH`
- Time-aware feature engineering using month, quarter, lag features, and efficiency ratios
- Chronological train/test split to reduce time-series leakage
- Flexible model backend selection:
  - `xgboost` if available
  - `lightgbm` if available
  - `sklearn` `HistGradientBoostingRegressor` as a fallback
- Automatic creation of `submission.csv`

## Project Structure

```text
.
|-- README.md
|-- submission_readable.csv
|-- .dist/
`-- week 2/
    |-- improved_model.py
    |-- submission.csv
    |-- tesla_deliveries_dataset_2015_2025.csv
    `-- catboost_info/
```

## Dataset

The dataset used by the script is:

- `week 2/tesla_deliveries_dataset_2015_2025.csv`

Main columns include:

- `Year`
- `Month`
- `Region`
- `Model`
- `Estimated_Deliveries`
- `Production_Units`
- `Avg_Price_USD`
- `Battery_Capacity_kWh`
- `Range_km`
- `CO2_Saved_tons`
- `Source_Type`
- `Charging_Stations`

## Model Pipeline

The main script is:

- `week 2/improved_model.py`

What it does:

1. Loads the Tesla deliveries dataset.
2. Sorts the data by `Region`, `Model`, `Year`, and `Month`.
3. Creates engineered features such as:
   - time index and quarter
   - seasonal sine/cosine month signals
   - pricing and battery efficiency ratios
   - lagged production and price features
4. Splits the data chronologically:
   - training data: `Year <= 2023`
   - test/prediction period: `Year >= 2024`
5. Encodes categorical columns:
   - `Region`
   - `Model`
   - `Source_Type`
6. Trains a boosted-tree regression model.
7. Writes predictions to `submission.csv`.

## Requirements

Install the core dependencies:

```bash
pip install numpy pandas scikit-learn
```

Optional model backends for better performance:

```bash
pip install xgboost
```

or

```bash
pip install lightgbm
```

## How to Run

From the project root:

```bash
python "week 2/improved_model.py"
```

You can also pass the dataset path explicitly:

```bash
python "week 2/improved_model.py" "week 2/tesla_deliveries_dataset_2015_2025.csv"
```

Or use an environment variable:

```bash
set TESLA_DATASET_PATH=week 2\tesla_deliveries_dataset_2015_2025.csv
python "week 2/improved_model.py"
```

## Outputs

Primary output:

- `week 2/submission.csv`

Columns:

- `Row_ID`
- `Predicted_Deliveries`

Additional reference output:

- `submission_readable.csv`

This file contains a more human-readable view of predictions alongside date and comparison fields such as:

- `Date`
- `Quarter`
- `Actual_Deliveries`
- `Difference`

## Notes

- The script uses a chronological split instead of shuffled validation to better match the forecasting setup.
- Negative predictions are clipped to zero before submission output is saved.
- The repository currently contains generated training artifacts inside `week 2/catboost_info/`.
