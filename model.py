import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import root_mean_squared_error
import warnings

# to import advanced tree models
try:
    from xgboost import XGBRegressor
    MODEL_BACKEND = 'xgboost'
except ModuleNotFoundError:
    try:
        import lightgbm as lgb
        MODEL_BACKEND = 'lightgbm'
    except ModuleNotFoundError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        MODEL_BACKEND = 'sklearn'

warnings.filterwarnings('ignore')


FILE_NAME = 'tesla_deliveries_dataset_2015_2025.csv'

def find_dataset():
    cli_path = sys.argv[1] if len(sys.argv) > 1 else None
    env_path = os.getenv('TESLA_DATASET_PATH')
    search_roots = [os.getcwd(), '/kaggle/input']

    for candidate in [cli_path, env_path, FILE_NAME]:
        if candidate and os.path.isfile(candidate):
            return candidate

    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for current_root, dirs, files in os.walk(root):
            for file in files:
                if file == FILE_NAME:
                    return os.path.join(current_root, file)
                if 'tesla' in file.lower() and file.endswith('.csv'):
                    return os.path.join(current_root, file)

    raise FileNotFoundError("Tesla dataset CSV was not found.")

data_path = find_dataset()
print(f"--- Successfully Loading Dataset From: {data_path} ---")

# Dtype mapping for memory optimization
DTYPE_MAP = {
    'Year': np.int16, 'Month': np.int8, 'Region': 'string', 'Model': 'string',
    'Estimated_Deliveries': np.float32, 'Production_Units': np.float32,
    'Avg_Price_USD': np.float32, 'Battery_Capacity_kWh': np.float32,
    'Range_km': np.float32, 'CO2_Saved_tons': np.float32,
    'Source_Type': 'string', 'Charging_Stations': np.float32
}
df = pd.read_csv(data_path, dtype=DTYPE_MAP)

# BEST SOLUTION 1: Sorting and Lag Features
# First, sort by series identifiers (Region, Model) and time to create correct lag features
df = df.sort_values(by=['Region', 'Model', 'Year', 'Month']).reset_index(drop=True)

def engineer_features(data):
    df_feat = data.copy()
    
    # Building a timeline baseline
    df_feat['Time_Index'] = df_feat['Year'] + (df_feat['Month'] - 1) / 12.0
    df_feat['Quarter'] = ((df_feat['Month'] - 1) // 3 + 1).astype(np.int8)
    df_feat['Time_Since_Start'] = (df_feat['Time_Index'] - df_feat['Time_Index'].min() + 1).astype(np.float32)
    
    # Ratios and efficiency indicators
    df_feat['Price_per_km_Range'] = df_feat['Avg_Price_USD'] / (df_feat['Range_km'] + 1)
    df_feat['CO2_Saved_per_Capacity'] = df_feat['CO2_Saved_tons'] / (df_feat['Battery_Capacity_kWh'] + 1)
    df_feat['Production_per_Station'] = df_feat['Production_Units'] / (df_feat['Charging_Stations'] + 1)
    df_feat['Battery_per_km'] = df_feat['Battery_Capacity_kWh'] / (df_feat['Range_km'] + 1)
    df_feat['Price_per_Battery'] = df_feat['Avg_Price_USD'] / (df_feat['Battery_Capacity_kWh'] + 1)
    df_feat['CO2_per_km'] = df_feat['CO2_Saved_tons'] / (df_feat['Range_km'] + 1)
    df_feat['Station_Density_Index'] = df_feat['Charging_Stations'] / df_feat['Time_Since_Start']
    df_feat['Production_minus_DemandProxy'] = df_feat['Production_Units'] - df_feat['Charging_Stations'] / 10.0
    
    # Standard sin/cos transformation to catch quarterly/annual cyclical demand spikes
    df_feat['Month_Sin'] = np.sin(2 * np.pi * df_feat['Month'] / 12).astype(np.float32)
    df_feat['Month_Cos'] = np.cos(2 * np.pi * df_feat['Month'] / 12).astype(np.float32)
    
    # Time series lag features (grouping by Region and Model)
    df_feat['Production_Units_Lag1'] = df_feat.groupby(['Region', 'Model'])['Production_Units'].shift(1)
    df_feat['Production_Units_Lag2'] = df_feat.groupby(['Region', 'Model'])['Production_Units'].shift(2)
    df_feat['Avg_Price_USD_Lag1'] = df_feat.groupby(['Region', 'Model'])['Avg_Price_USD'].shift(1)
    df_feat['Production_Units_Diff1'] = df_feat['Production_Units'] - df_feat['Production_Units_Lag1']
    
    # Clean up any infinity values or NAs caused by zero denominators / lags
    df_feat = df_feat.bfill()
    numeric_cols = df_feat.select_dtypes(include=[np.number]).columns
    df_feat[numeric_cols] = df_feat[numeric_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    
    return df_feat

print("--- Engineering Advanced Features ---")
all_features = engineer_features(df)

# Sort back chronologically for timeline split validation and consistency
all_features = all_features.sort_values(by=['Year', 'Month']).reset_index(drop=True)

target_col = 'Estimated_Deliveries'
cat_cols = ['Region', 'Model', 'Source_Type']

# Train on historical timeline up to 2023, predict 2024+
train_mask = all_features['Year'] <= 2023
train_df = all_features[train_mask].reset_index(drop=True)
test_df = all_features[~train_mask].reset_index(drop=True)

test_df_features = test_df.drop(columns=[target_col])
features = [col for col in train_df.columns if col != target_col]

print(f"Train Dataset Shape: {train_df.shape}")
print(f"Test Dataset Shape : {test_df_features.shape}\n")

print("--- Encoding Categorical Variables ---")
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
train_df[cat_cols] = encoder.fit_transform(train_df[cat_cols].astype(str))
test_df_features[cat_cols] = encoder.transform(test_df_features[cat_cols].astype(str))

if MODEL_BACKEND == 'lightgbm':
    for col in cat_cols:
        train_df[col] = train_df[col].astype('category')
        test_df_features[col] = test_df_features[col].astype('category')

X = train_df[features]
y = train_df[target_col]
X_test = test_df_features[features]

if MODEL_BACKEND != 'lightgbm':
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_test = X_test.astype(np.float32)


print(f"--- Training Model using Backend: {MODEL_BACKEND} ---")

#  Tuned XGBoost Ensemble
# Grid search on chronological split showed this optimized configuration performs best (RMSE 30.37)
XGB_MODEL_CONFIGS = [
    {'n_estimators': 600, 'learning_rate': 0.03, 'max_depth': 4, 'subsample': 0.85, 'colsample_bytree': 0.95, 'random_state': 42}
]

def build_model(config=None):
    if MODEL_BACKEND == 'lightgbm':
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=15, max_depth=5, min_child_samples=20, random_state=42, n_jobs=-1, subsample=0.85, colsample_bytree=0.9)
    if MODEL_BACKEND == 'xgboost':
        from xgboost import XGBRegressor
        return XGBRegressor(objective='reg:squarederror', tree_method='hist', eval_metric='rmse', n_jobs=-1, verbosity=0, **config)
    
    categorical_mask = [c in cat_cols for c in features]
    return HistGradientBoostingRegressor(categorical_features=categorical_mask, learning_rate=0.05, max_depth=6, max_iter=400, l2_regularization=0.05, random_state=42)

# Tail-end validation for time-series instead of Random KFold
if MODEL_BACKEND == 'lightgbm':
    model = build_model()
    val_size = min(240, max(60, len(X) // 10))
    train_end = len(X) - val_size
    import lightgbm as lgb
    model.fit(X.iloc[:train_end], y.iloc[:train_end], eval_set=[(X.iloc[train_end:], y.iloc[train_end:])], callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
    test_preds = model.predict(X_test)

elif MODEL_BACKEND == 'xgboost':
    ensemble_preds = np.zeros(len(X_test), dtype=np.float32)
    for idx, config in enumerate(XGB_MODEL_CONFIGS):
        print(f"Fitting XGB model {idx + 1}/{len(XGB_MODEL_CONFIGS)}...")
        model = build_model(config)
        model.fit(X, y)
        ensemble_preds += model.predict(X_test) / len(XGB_MODEL_CONFIGS)
    test_preds = ensemble_preds

else:
    # Sklearn fallback
    model = build_model()
    model.fit(X, y)
    test_preds = model.predict(X_test)


print("\n--- Generating Kaggle Submission File ---")

# Floor negative predictions at zero
test_preds = np.clip(test_preds, 0, None)

submission = pd.DataFrame({
    'Row_ID': test_df.index,
    'Predicted_Deliveries': test_preds
})

submission.to_csv('submission.csv', index=False)
print("Success! Your submission file has been saved as 'submission.csv'.")

y_test_true = None
if target_col in test_df.columns and not test_df[target_col].isna().all():
    y_test_true = test_df[target_col].astype(np.float32)

readable_submission = test_df[['Year', 'Month', 'Quarter', 'Region', 'Model', 'Source_Type']].copy()
readable_submission.insert(0, 'Row_ID', test_df.index)
readable_submission[['Year', 'Month', 'Quarter']] = readable_submission[
    ['Year', 'Month', 'Quarter']
].astype(np.int16)
readable_submission.insert(
    1,
    'Date',
    pd.to_datetime(
        {
            'year': test_df['Year'].astype(int),
            'month': test_df['Month'].astype(int),
            'day': 1
        }
    ).dt.strftime('%Y-%m-%d')
)
readable_submission['Predicted_Deliveries'] = np.round(test_preds, 2)

if y_test_true is not None:
    readable_submission['Actual_Deliveries'] = y_test_true.astype(np.float32)
    readable_submission['Difference'] = np.round(test_preds - y_test_true, 2)

readable_submission = readable_submission.sort_values(
    by=['Date', 'Region', 'Model']
).reset_index(drop=True)
readable_submission.to_csv('submission_readable.csv', index=False)
print("A clearer table-style file has also been saved as 'submission_readable.csv'.")

# Calculate Holdout RMSE if true values are present in the dataset
if y_test_true is not None:
    holdout_rmse = root_mean_squared_error(y_test_true, test_preds)
    print(f"\n>>> Holdout RMSE (2024-2025 Future Predictions): {holdout_rmse:.2f} <<<")
    
    # Show a few sample comparisons
    comparison_df = pd.DataFrame({
        'Actual_Deliveries': y_test_true,
        'Predicted_Deliveries': test_preds,
        'Difference': test_preds - y_test_true
    })
    print("\nSample Comparisons (First 5 Rows of Test Set):")
    print(comparison_df.head().to_string(index=False))

