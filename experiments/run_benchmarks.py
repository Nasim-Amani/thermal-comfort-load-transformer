"""
Classical benchmarks (Table 7): MLR, SARIMAX and Prophet.

Every benchmark receives the same information set as the Transformer
(Indices + Calendar configuration), evaluated one step ahead:
  - load, DI and WCI of hours t-23 ... t
  - harmonic calendar features of the target hour t+1 (known in advance)

All models are scored on exactly the same target hours as the deep models:
hours 24 ... 2189 of each test block (2,166 hours per fold).
Lacking early stopping, the benchmarks are trained on training + validation windows.

Examples (run from the repository root):
    python experiments/run_benchmarks.py                    # all three models
    python experiments/run_benchmarks.py --models mlr sarimax
"""
import argparse
import logging
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

from src import config
from src.data import add_calendar_features, load_data, rolling_folds
from src.metrics import compute_metrics, summarise
from src.utils import save_fold_outputs

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description="One-step-ahead classical benchmarks.")
    p.add_argument("--models", nargs="+", default=["mlr", "sarimax", "prophet"],
                   choices=["mlr", "sarimax", "prophet"])
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--out", default="results")
    return p.parse_args()


def build_lagged_frame(df):
    """
    Each row is a TARGET hour (t+1).
    <var>_lag1 = value at t, ..., <var>_lag24 = value at t-23, for Load, DI and WCI.
    Calendar columns are not shifted: they describe the target hour.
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
    """Same fold boundaries as the deep models; benchmarks train on train + validation."""
    train_size = config.TRAIN_SIZE + config.VAL_SIZE
    for fold, tr, va, te in rolling_folds(len(df)):
        train_df = df.iloc[tr.start:va.stop].dropna()      # drops only the first 24 hours of fold 1
        test_df = df.iloc[te]
        assert len(train_df) <= train_size
        yield fold, train_df, test_df


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def run_mlr(df, lag_cols, out_dir):
    """MLR on the 72 lagged values + 6 target-hour calendar features (78 predictors)."""
    features = lag_cols + config.CALENDAR_COLS
    results = []
    for fold, train_df, test_df in benchmark_folds(df):
        ev = test_df.iloc[config.LOOKBACK:]                 # same 2,166 target hours
        model = LinearRegression().fit(train_df[features], train_df[config.TARGET])
        preds = model.predict(ev[features])
        results.append({**compute_metrics(ev[config.TARGET], preds), "fold": fold})
        save_fold_outputs(out_dir, fold, ev[config.TARGET].values, preds)
    return summarise("MLR (24-h lags + calendar)", results)


def run_sarimax(df, out_dir):
    """
    SARIMAX(1,0,1)(1,0,1)_24, orders fixed a priori.
    Exogenous inputs: DI_t, WCI_t (values at the forecast origin) + target-hour calendar.
    Load history enters through the AR/MA terms. After fitting, the model is run through the
    test block with fixed parameters, updating with the observed load every hour, so each
    forecast uses only data up to the previous hour.
    """
    import statsmodels.api as sm

    exog = ["DI_temp_lag1", "WC_temp_lag1"] + config.CALENDAR_COLS
    results = []
    for fold, train_df, test_df in benchmark_folds(df):
        print(f"Fitting SARIMAX fold {fold} (slow)...")
        scaler = MinMaxScaler().fit(train_df[exog])
        model = sm.tsa.statespace.SARIMAX(
            endog=train_df[config.TARGET].values,
            exog=scaler.transform(train_df[exog]),
            order=(1, 0, 1), seasonal_order=(1, 0, 1, 24),
            enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=200)             # enough iterations to converge
        print(f"  converged: {res.mle_retvals.get('converged')}   AIC: {res.aic:.1f}")

        res_test = res.extend(endog=test_df[config.TARGET].values,
                              exog=scaler.transform(test_df[exog]))
        preds = np.asarray(res_test.fittedvalues)[config.LOOKBACK:]   # one-step-ahead forecasts
        actual = test_df[config.TARGET].iloc[config.LOOKBACK:].values
        results.append({**compute_metrics(actual, preds), "fold": fold})
        save_fold_outputs(out_dir, fold, actual, preds)
    return summarise("SARIMAX one-step-ahead", results)


def run_prophet(df, lag_cols, out_dir):
    """
    Prophet (default settings) with the same 72 lagged values as extra regressors.
    Its built-in daily, weekly and yearly seasonality models the calendar effects.
    Prophet has no autoregressive component; past load enters only through the regressors.
    """
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    results = []
    for fold, train_df, test_df in benchmark_folds(df):
        print(f"Fitting Prophet fold {fold} (72 regressors, slower)...")
        tr = train_df.reset_index().rename(columns={config.DATETIME_COL: "ds", config.TARGET: "y"})
        ev = test_df.iloc[config.LOOKBACK:].reset_index().rename(
            columns={config.DATETIME_COL: "ds", config.TARGET: "y"})

        scaler = MinMaxScaler().fit(tr[lag_cols])              # fitted on training data only
        tr[lag_cols] = scaler.transform(tr[lag_cols])
        ev[lag_cols] = scaler.transform(ev[lag_cols])

        m = Prophet(seasonality_mode="additive", daily_seasonality=True,
                    weekly_seasonality=True, yearly_seasonality=True,
                    uncertainty_samples=0)                     # point forecasts only
        for c in lag_cols:
            m.add_regressor(c)
        m.fit(tr[["ds", "y"] + lag_cols])
        preds = m.predict(ev[["ds"] + lag_cols])["yhat"].values
        results.append({**compute_metrics(ev["y"], preds), "fold": fold})
        save_fold_outputs(out_dir, fold, ev["y"].values, preds)
    return summarise("Prophet (24-h lagged regressors)", results)


def main():
    args = parse_args()
    np.random.seed(config.SEED)

    df, lag_cols = build_lagged_frame(load_data(args.data))
    print(df[[config.TARGET, f"{config.TARGET}_lag1", f"{config.TARGET}_lag24"]].iloc[24:27])  # lag check

    runners = {
        "mlr":     lambda d: run_mlr(df, lag_cols, d),
        "sarimax": lambda d: run_sarimax(df, d),
        "prophet": lambda d: run_prophet(df, lag_cols, d),
    }
    table = {}
    for name in args.models:
        out_dir = os.path.join(args.out, f"benchmark_{name}")
        summary = runners[name](out_dir)
        summary.to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)
        table[name.upper()] = {
            "MAPE (%)": f"{summary.MAPE.mean():.2f} ± {summary.MAPE.std(ddof=0):.2f}",
            "R2": f"{summary.R2.mean():.4f} ± {summary.R2.std(ddof=0):.4f}",
            "MAE": f"{summary.MAE.mean():.2f}",
        }

    print("\n=== Table 7 (classical benchmarks) ===")
    print(pd.DataFrame(table).T.to_string())


if __name__ == "__main__":
    main()
