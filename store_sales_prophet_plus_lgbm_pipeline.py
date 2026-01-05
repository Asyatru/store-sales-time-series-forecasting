# store_sales_final_pipeline_optimized.py
import os
import gc
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import mean_squared_log_error
import lightgbm as lgb
import optuna
from prophet import Prophet
from scipy.optimize import minimize
from collections import defaultdict

np.random.seed(42)

# -----------------------
# CONFIG
# -----------------------
DATA_DIR = r"C:\Users\nasty\.vscode\store-sales-time-series-forecasting"
SEED = 42
TARGET = "sales"
N_FOLDS = 3
LAGS = [1, 2, 3, 7, 14, 28]
WINDOWS = [7, 14]
MIN_HISTORY = 200
OPTUNA_TRIALS_LGBM = 5
RETRAIN_ON_FULL = False

# -----------------------
# HELPERS
# -----------------------
def rmsle(y_true, y_pred):
    return np.sqrt(mean_squared_log_error(np.clip(y_true,0,None), np.clip(y_pred,0,None)))

def safe_read_csv(path, **kwargs):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path, **kwargs)

# -----------------------
# LOAD DATA
# -----------------------
print("Loading files from:", DATA_DIR)
train = safe_read_csv(os.path.join(DATA_DIR, "train.csv"), parse_dates=["date"])
test = safe_read_csv(os.path.join(DATA_DIR, "test.csv"), parse_dates=["date"])
stores = safe_read_csv(os.path.join(DATA_DIR, "stores.csv"))
oil = safe_read_csv(os.path.join(DATA_DIR, "oil.csv"), parse_dates=["date"])
transactions = safe_read_csv(os.path.join(DATA_DIR, "transactions.csv"), parse_dates=["date"])

print(f"Train shape: {train.shape}, Test shape: {test.shape}")

# -----------------------
# DATA PREPROCESSING
# -----------------------
print("Preprocessing...")

# Oil preprocessing
oil['dcoilwtico'] = oil['dcoilwtico'].interpolate().fillna(method='bfill')

# Merges
train = train.merge(stores, on="store_nbr", how="left")
test = test.merge(stores, on="store_nbr", how="left")
train = train.merge(oil, on="date", how="left")
test = test.merge(oil, on="date", how="left")
train = train.merge(transactions, on=["date","store_nbr"], how="left")
test = test.merge(transactions, on=["date","store_nbr"], how="left")

train[TARGET] = train[TARGET].clip(lower=0.0)

# Date features
for df in (train, test):
    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["dayofweek"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype("int8")
    if "onpromotion" in df.columns:
        df["onpromotion"] = df["onpromotion"].fillna(False).astype("int8")
    else:
        df["onpromotion"] = 0

# -----------------------
# FEATURE ENGINEERING
# -----------------------
print("Creating features...")

# Сначала фильтруем series с достаточной историей
print("Filtering series with sufficient history...")
series_lengths = train.groupby(["store_nbr", "family"]).size()
valid_series = series_lengths[series_lengths > MIN_HISTORY].index.tolist()
print(f"Keeping {len(valid_series)} series out of {len(series_lengths)}")

# Фильтруем train чтобы оставить только valid series (Filtering the train to keep only valid series)
train = train.set_index(["store_nbr", "family"]).loc[valid_series].reset_index()

# Сортируем для lag features (Sorting for lag features)
train = train.sort_values(["store_nbr","family","date"]).reset_index(drop=True)

# Создаем lag features (Creating lag features)
print("Creating lag features...")
for lag in LAGS:
    train[f"lag_{lag}"] = train.groupby(["store_nbr","family"])[TARGET].shift(lag)

# Базовые агрегаты (Basic units)
print("Creating aggregates...")
agg_family = train.groupby("family")[TARGET].agg(["mean","std"]).reset_index().rename(
    columns={"mean":"family_mean","std":"family_std"})
agg_store = train.groupby("store_nbr")[TARGET].agg(["mean","std"]).reset_index().rename(
    columns={"mean":"store_mean","std":"store_std"})

train = train.merge(agg_family, on="family", how="left")
test = test.merge(agg_family, on="family", how="left")
train = train.merge(agg_store, on="store_nbr", how="left")
test = test.merge(agg_store, on="store_nbr", how="left")

# Определяем фичи - ТОЛЬКО ТЕ, КОТОРЫЕ ДЕЙСТВИТЕЛЬНО СУЩЕСТВУЮТ (We define the features - ONLY THOSE THAT REALLY EXIST)
FEATURES = [
    "store_nbr", "family", "cluster", "onpromotion",
    "day", "month", "year", "dayofweek", "is_weekend",
    "family_mean", "family_std", "store_mean", "store_std",
    "transactions", "dcoilwtico"
]

# Добавляем только существующие lag features (Adding only existing lag features)
existing_lags = []
for lag in LAGS:
    lag_col = f"lag_{lag}"
    if lag_col in train.columns:
        FEATURES.append(lag_col)
        existing_lags.append(lag)

print(f"Using lags: {existing_lags}")
print(f"Total features: {len(FEATURES)}")

# Подготавливаем данные для обучения (Preparing data for training)
train_model = train.dropna(subset=[f"lag_{min(existing_lags)}"]).copy()
train_model = train_model.sort_values("date").reset_index(drop=True)

# Проверяем, что все фичи существуют (Checking that all features exist)
missing_features = [f for f in FEATURES if f not in train_model.columns]
if missing_features:
    print(f"Warning: Missing features: {missing_features}")
    FEATURES = [f for f in FEATURES if f in train_model.columns]

X = train_model[FEATURES]
y = np.log1p(train_model[TARGET].values)

# Конвертируем категориальные фичи (Converting categorical features)
categorical_features = ['store_nbr', 'family', 'cluster']
for col in categorical_features:
    if col in X.columns:
        X[col] = X[col].astype('category')

print(f"Final training data shape: {X.shape}")

# -----------------------
# TIME-BASED FOLDS
# -----------------------
print("Creating time-based folds...")
unique_dates = train_model["date"].unique()
fold_dates = np.array_split(unique_dates, N_FOLDS + 1)

folds = []
for i in range(N_FOLDS):
    train_dates = np.concatenate(fold_dates[:i+1])
    val_dates = fold_dates[i+1]
    tr_idx = train_model[train_model["date"].isin(train_dates)].index
    va_idx = train_model[train_model["date"].isin(val_dates)].index
    folds.append((tr_idx, va_idx))

print(f"Created {len(folds)} folds")

# -----------------------
# LIGHTGBM TRAINING
# -----------------------
print("Training LightGBM...")

lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.1,
    "num_leaves": 64,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "verbosity": -1,
    "seed": SEED
}

models_lgb = []
oof_preds = np.zeros(len(train_model))

for i, (tr_idx, va_idx) in enumerate(folds):
    print(f"Fold {i+1}/{len(folds)}")
    dtrain = lgb.Dataset(X.loc[tr_idx], np.log1p(train_model.loc[tr_idx, TARGET].values), 
                        categorical_feature=categorical_features)
    dval = lgb.Dataset(X.loc[va_idx], np.log1p(train_model.loc[va_idx, TARGET].values), 
                      categorical_feature=categorical_features)
    
    model = lgb.train(
        lgb_params, 
        dtrain, 
        num_boost_round=1000,
        valid_sets=[dtrain, dval],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=100),
            lgb.log_evaluation(100)
        ]
    )
    models_lgb.append(model)
    oof_preds[va_idx] = model.predict(X.loc[va_idx], num_iteration=model.best_iteration)
    gc.collect()

oof_true = train_model[TARGET].values
oof_pred = np.expm1(oof_preds).clip(min=0.0)
print(f"LGBM OOF RMSLE: {rmsle(oof_true, oof_pred):.4f}")

# -----------------------
# DATA PREPARATION FOR FORECASTING
# -----------------------
print("Preparing for test predictions...")

# Готовим исторические данные (Preparing historical data)
history_df = train[['store_nbr','family','date','sales']].copy()
series = {}
for (s, f), dfh in history_df.groupby(['store_nbr', 'family']):
    srs = dfh.set_index('date')['sales'].sort_index()
    series[(s, f)] = srs.copy()

# СОРТИРУЕМ test ДЛЯ ПРЕДСКАЗАНИЙ - ИСПРАВЛЕНИЕ ОШИБКИ (SORTING test FOR PREDICTIONS - CORRECTING ERRORS)
test_sorted = test.sort_values(["date","store_nbr","family"]).reset_index(drop=True)
print(f"Test data prepared for predictions: {test_sorted.shape}")

# -----------------------
# SIMPLE PROPHET (optional)
# -----------------------
use_prophet = False  # Можно отключить Prophet для скорости (You can disable the Prophet for speed)
prophet_preds = None

if use_prophet:
    print("Fast Prophet for top groups...")
    train_small = train.copy()
    train_small["group"] = train_small["store_nbr"].astype(str) + "_" + train_small["family"].astype(str)
    agg = train_small.groupby(["date", "group"])["sales"].sum().reset_index()
    
    # Только топ-20 групп для скорости (Only the top 20 groups for speed)
    group_sales = agg.groupby("group")["sales"].sum().sort_values(ascending=False)
    top_groups = group_sales.head(20).index.tolist()
    print(f"Training Prophet on top {len(top_groups)} groups")
    
    test_dates = sorted(test["date"].unique())
    group_forecasts = {}
    
    for g in tqdm(top_groups, desc="Prophet"):
        grp = agg[agg["group"] == g][["date","sales"]].rename(columns={"date":"ds","sales":"y"})
        try:
            m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
            m.fit(grp)
            future = m.make_future_dataframe(periods=len(test_dates), freq="D")
            fc = m.predict(future)
            fc_vals = fc.set_index("ds").reindex(test_dates)["yhat"].values
            group_forecasts[g] = fc_vals
        except Exception:
            group_forecasts[g] = np.full(len(test_dates), grp["y"].mean())
    
    # Для остальных групп - среднее (For the other groups, the average is)
    default_forecast = agg.groupby("group")["sales"].mean().mean()
    for g in agg["group"].unique():
        if g not in group_forecasts:
            group_forecasts[g] = np.full(len(test_dates), default_forecast)
    
    # Маппинг прогнозов (Mapping forecasts)
    date_index = {d:i for i,d in enumerate(test_dates)}
    prophet_preds = np.zeros(len(test_sorted))
    family_shares = train.groupby("family")["sales"].mean() / train["sales"].mean()
    family_shares = family_shares.to_dict()
    
    for i, r in test_sorted.iterrows():
        key = str(r["store_nbr"]) + "_" + r["family"]
        base = group_forecasts.get(key, np.zeros(len(test_dates)))[date_index[r["date"]]]
        share = family_shares.get(r["family"], 0.01)
        prophet_preds[i] = max(base * share, 0.0)

# -----------------------
# TEST PREDICTIONS
# -----------------------
print("Making test predictions...")

lgb_preds = np.zeros(len(test_sorted))

# Используем последнюю модель для предсказаний (We use the latest model for predictions)
model = models_lgb[-1]

for idx, row in tqdm(test_sorted.iterrows(), total=len(test_sorted), desc="Test predictions"):
    d = row["date"]; s = row["store_nbr"]; f = row["family"]
    feats = {}
    
    # Базовые фичи (Basic features)
    feats["store_nbr"] = s
    feats["family"] = f
    feats["cluster"] = row.get("cluster", 1)
    feats["onpromotion"] = int(row.get("onpromotion",0))
    feats["day"] = d.day
    feats["month"] = d.month
    feats["year"] = d.year
    feats["dayofweek"] = d.dayofweek
    feats["is_weekend"] = int(d.dayofweek >= 5)
    feats["family_mean"] = row.get("family_mean", 0.0)
    feats["family_std"] = row.get("family_std", 0.0)
    feats["store_mean"] = row.get("store_mean", 0.0)
    feats["store_std"] = row.get("store_std", 0.0)
    feats["transactions"] = row.get("transactions", 0.0)
    feats["dcoilwtico"] = row.get("dcoilwtico", 0.0)
    
    # Lag features
    srs = series.get((s, f), pd.Series(dtype="float64"))
    for lag in existing_lags:
        val = srs.get(d - pd.Timedelta(days=lag), np.nan)
        feats[f"lag_{lag}"] = float(val) if not pd.isna(val) else 0.0
    
    # Создаем DataFrame только с существующими фичами (Creating a DataFrame with only existing features)
    xrow_dict = {}
    for feature in FEATURES:
        if feature in feats:
            xrow_dict[feature] = [feats[feature]]
    
    xrow = pd.DataFrame(xrow_dict)
    
    # Конвертируем категориальные фичи (Converting categorical features)
    for col in categorical_features:
        if col in xrow.columns:
            xrow[col] = xrow[col].astype('category')
    
    # Prediction
    if not xrow.empty:
        pr = model.predict(xrow, num_iteration=model.best_iteration)[0]
        lgb_preds[idx] = max(float(np.expm1(pr)), 0.0)
    else:
        lgb_preds[idx] = row.get("family_mean", 0.0)

# -----------------------
# FINAL PREDICTIONS
# -----------------------
print("Creating final predictions...")

if use_prophet and prophet_preds is not None:
    # Blending with Prophet 
    final_preds = 0.8 * lgb_preds + 0.2 * prophet_preds
    print("Used LGBM + Prophet blending")
else:
    # LGBM only
    final_preds = lgb_preds
    print("Used LGBM only")

# -----------------------
# SAVE SUBMISSION
# -----------------------
out = test_sorted[["id"]].copy()
out["sales"] = final_preds
out.to_csv("submission_fixed.csv", index=False)
print("Saved submission_fixed.csv")
print("Pipeline completed successfully!")