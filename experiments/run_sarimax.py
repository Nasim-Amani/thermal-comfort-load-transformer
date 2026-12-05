"""SARIMAX"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import warnings

import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import MinMaxScaler

from src import config
from src.data import benchmark_folds, build_lagged_frame, load_data
from src.metrics import compute_metrics, summarise
from src.utils import save_fold_outputs

warnings.filterwarnings("ignore")


def main():
    p = argparse.ArgumentParser(description="One-step-ahead SARIMAX benchmark.")
    p.add_argument("--data", required=True, help="path to the dataset CSV")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    df, _ = build_lagged_frame(load_data(args.data))
    exog = ["DI_temp_lag1", "WC_temp_lag1"] + config.CALENDAR_COLS   # DI, WCI at t + calendar of t+1
    out_dir = os.path.join(args.out, "benchmark_sarimax")

    results = []
    for fold, train_df, test_df in benchmark_folds(df):
        print(f"Fitting SARIMAX fold {fold} (slow)...")
        scaler = MinMaxScaler().fit(train_df[exog])
        model = sm.tsa.statespace.SARIMAX(
            endog=train_df[config.TARGET].values,
            exog=scaler.transform(train_df[exog]),
            order=(1, 0, 1), seasonal_order=(1, 0, 1, 24),
            enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=200)        # enough iterations to converge
        print(f"  converged: {res.mle_retvals.get('converged')}   AIC: {res.aic:.1f}")

        # Run through the test block with fixed parameters, updating with the observed load every hour
        res_test = res.extend(endog=test_df[config.TARGET].values,
                              exog=scaler.transform(test_df[exog]))
        preds = np.asarray(res_test.fittedvalues)[config.LOOKBACK:]   # one-step-ahead forecasts
        actual = test_df[config.TARGET].iloc[config.LOOKBACK:].values
        results.append({**compute_metrics(actual, preds), "fold": fold})
        save_fold_outputs(out_dir, fold, actual, preds)

    summarise("SARIMAX", results).to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)


if __name__ == "__main__":
    main()