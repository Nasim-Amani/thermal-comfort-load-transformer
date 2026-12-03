"""
Data loading, calendar encoding, rolling-window folds and fold-wise scaling.
"""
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


def load_data(path=config.DATA_PATH):
    """Read the hourly dataset and use the timestamp as index."""
    df = pd.read_csv(path)
    df[config.DATETIME_COL] = pd.to_datetime(df[config.DATETIME_COL])
    return df.set_index(config.DATETIME_COL)


def add_calendar_features(df):
    """Add sin/cos encodings of hour (P=24), day of week (P=7, 0 = Monday) and month (P=12)."""
    df = df.copy()
    df["Hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["DayOfWeek_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["DayOfWeek_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["Month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    return df


def shift_calendar_one_hour(df):
    """
    Advance the calendar features by one hour (LSTM option).

    Each row k then carries the calendar of hour k+1, so the last step of a
    24-hour window (k = t) holds the calendar of the target hour t+1, the same
    information the Transformer receives through its decoder token.
    The calendar is deterministic and known in advance, so this uses no future data.
    """
    df = df.copy()
    df[config.CALENDAR_COLS] = df[config.CALENDAR_COLS].shift(-1)
    return df.dropna()   # removes only the last hour (its shifted calendar is undefined)


def rolling_folds(n_samples,
                  train_size=config.TRAIN_SIZE,
                  val_size=config.VAL_SIZE,
                  test_size=config.TEST_SIZE,
                  step_size=config.STEP_SIZE):
    """
    Yield (fold_number, train_slice, val_slice, test_slice) as positional index slices.

    The window of train + validation + test moves forward by `step_size` hours.
    Folds whose test block would run past the end of the data are skipped.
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

    Returns the scaled copies and the target scaler (to transform forecasts back to MW).
    """
    train_df, val_df, test_df = train_df.copy(), val_df.copy(), test_df.copy()
    f_scaler = MinMaxScaler().fit(train_df[feature_cols])
    t_scaler = MinMaxScaler().fit(train_df[[target_col]])

    for part in (train_df, val_df, test_df):
        part[feature_cols] = f_scaler.transform(part[feature_cols])
        part[[target_col]] = t_scaler.transform(part[[target_col]])

    return train_df, val_df, test_df, t_scaler
