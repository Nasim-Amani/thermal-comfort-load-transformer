"""Prophet"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import logging

from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler

from src import config
from src.data import benchmark_folds, build_lagged_frame, load_data
from src.metrics import compute_metrics, summarise
from src.utils import save_fold_outputs

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)


def main():
    p = argparse.ArgumentParser(description="One-step-ahead Prophet benchmark.")
    p.add_argument("--data", required=True, help="path to the dataset CSV")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    df, lag_cols = build_lagged_frame(load_data(args.data))
    rename = {config.DATETIME_COL: "ds", config.TARGET: "y"}
    out_dir = os.path.join(args.out, "benchmark_prophet")

    results = []
    for fold, train_df, test_df in benchmark_folds(df):
        print(f"Fitting Prophet fold {fold} (72 regressors, slower)...")
        tr = train_df.reset_index().rename(columns=rename)
        ev = test_df.iloc[config.LOOKBACK:].reset_index().rename(columns=rename)   # same 2,166 target hours

        scaler = MinMaxScaler().fit(tr[lag_cols])       # fitted on training data only
        tr[lag_cols] = scaler.transform(tr[lag_cols])
        ev[lag_cols] = scaler.transform(ev[lag_cols])

        # Built-in daily, weekly and yearly seasonality; past load enters only through the regressors
        m = Prophet(seasonality_mode="additive", daily_seasonality=True,
                    weekly_seasonality=True, yearly_seasonality=True,
                    uncertainty_samples=0)              # point forecasts only
        for c in lag_cols:
            m.add_regressor(c)
        m.fit(tr[["ds", "y"] + lag_cols])
        preds = m.predict(ev[["ds"] + lag_cols])["yhat"].values
        results.append({**compute_metrics(ev["y"], preds), "fold": fold})
        save_fold_outputs(out_dir, fold, ev["y"].values, preds)

    summarise("Prophet", results).to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)


if __name__ == "__main__":
    main()