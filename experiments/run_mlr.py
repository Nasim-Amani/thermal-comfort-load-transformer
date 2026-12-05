"""MLR"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from sklearn.linear_model import LinearRegression

from src import config
from src.data import benchmark_folds, build_lagged_frame, load_data
from src.metrics import compute_metrics, summarise
from src.utils import save_fold_outputs


def main():
    p = argparse.ArgumentParser(description="One-step-ahead MLR benchmark.")
    p.add_argument("--data", required=True, help="path to the dataset CSV")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    df, lag_cols = build_lagged_frame(load_data(args.data))
    features = lag_cols + config.CALENDAR_COLS          # 72 lags + 6 calendar features
    out_dir = os.path.join(args.out, "benchmark_mlr")

    results = []
    for fold, train_df, test_df in benchmark_folds(df):
        ev = test_df.iloc[config.LOOKBACK:]             # same 2,166 target hours
        model = LinearRegression().fit(train_df[features], train_df[config.TARGET])
        preds = model.predict(ev[features])
        results.append({**compute_metrics(ev[config.TARGET], preds), "fold": fold})
        save_fold_outputs(out_dir, fold, ev[config.TARGET].values, preds)

    summarise("MLR", results).to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)


if __name__ == "__main__":
    main()