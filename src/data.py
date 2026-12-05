"""Data loading, thermal comfort indices, harmonic calendar encoding, rolling-window folds and fold-wise scaling."""
import os
import random

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src import config


def set_global_determinism(seed=config.SEED):
    """Fix all random seeds and request deterministic TensorFlow operations."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
    print(f"Global random seed set to {seed}. Deterministic operations enabled.")

def load_data(path):
    """Read the hourly dataset and use the timestamp as index."""
    df = pd.read_csv(path)
    df[config.DATETIME_COL] = pd.to_datetime(df[config.DATETIME_COL])
    return df.set_index(config.DATETIME_COL)

def discomfort_index(T, RH):
    """Discomfort Index from temperature T and relative humidity RH."""
    return 1.8 * T + 32 - (0.55 - 0.0055 * RH) * (1.8 * T - 26)


def wind_chill_index(T, WS):
    """Wind Chill Index from temperature T and wind speed WS."""
    return 13.12 + 0.6215 * T - 11.37 * WS ** 0.16 + 0.3965 * T * WS ** 0.16
    
def add_calendar_features(df):
    """Add sin/cos encodings of hour (P=24), day of week (P=7) and month (P=12)."""
    df = df.copy()
    df["Hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["DayOfWeek_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["DayOfWeek_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["Month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    return df


def rolling_folds(n_samples,
                  train_size=config.TRAIN_SIZE,
                  val_size=config.VAL_SIZE,
                  test_size=config.TEST_SIZE,
                  step_size=config.STEP_SIZE):
    """
    Yield (fold_number, train_slice, val_slice, test_slice) as positional index slices.
    """
    fold = 1
    for start in range(0, n_samples - train_size - val_size, step_size):
        train_end = start + train_size
        val_end = train_end + val_size
        test_end = val_end + test_size
        if test_end > n_samples:
            break
        yield fold, slice(start, train_end), slice(train_end, val_end), slice(val_end, test_end)
        fold += 1


def scale_fold(train_df, val_df, test_df, feature_cols, target_col=config.TARGET):
    """
    Min-Max scale features and target with parameters fitted on the training window only.
    """
    train_df, val_df, test_df = train_df.copy(), val_df.copy(), test_df.copy()
    f_scaler = MinMaxScaler().fit(train_df[feature_cols])
    t_scaler = MinMaxScaler().fit(train_df[[target_col]])

    for part in (train_df, val_df, test_df):
        part[feature_cols] = f_scaler.transform(part[feature_cols])
        part[[target_col]] = t_scaler.transform(part[[target_col]])

    return train_df, val_df, test_df, t_scaler


def build_lagged_frame(df):
    """
    One row per target hour t+1. Predictors: Load, DI and WCI at t, t-1, ..., t-23
    (<var>_lag1 ... <var>_lag24) and the calendar of hour t+1 (known in advance).
    """
    df = add_calendar_features(df)
    lag_cols = []
    for var in [config.TARGET, "DI_temp", "WC_temp"]:
        for k in range(1, config.LOOKBACK + 1):
            name = f"{var}_lag{k}"
            df[name] = df[var].shift(k)
            lag_cols.append(name)
    return df, lag_cols


def benchmark_folds(df):
    """Same fold boundaries as the deep models; without early stopping, benchmarks train on train + validation."""
    for fold, tr, va, te in rolling_folds(len(df)):
        train_df = df.iloc[tr.start:va.stop].dropna()      # drops only the first 24 hours of fold 1
        test_df = df.iloc[te]
        yield fold, train_df, test_df
