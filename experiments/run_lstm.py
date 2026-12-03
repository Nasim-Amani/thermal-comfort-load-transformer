"""
LSTM experiments (Tables 5 and 6).

Examples (run from the repository root):
    python experiments/run_lstm.py --scenario indices                 # Table 5, Indices
    python experiments/run_lstm.py --scenario indices --calendar      # Table 6, Indices + Calendar
    python experiments/run_lstm.py --scenario indices --calendar --shift-calendar
        # calendar advanced by one hour, so the LSTM also sees the calendar of the target hour

Outputs go to results/<run name>/: fold metrics, test forecasts and loss histories.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from src import config
from src.data import add_calendar_features, load_data, rolling_folds, scale_fold, set_global_determinism


def parse_args():
    p = argparse.ArgumentParser(description="Rolling-window evaluation of the LSTM.")
    p.add_argument("--scenario", choices=config.SCENARIOS.keys(), required=True)
    p.add_argument("--calendar", action="store_true", help="add harmonic calendar features")
    p.add_argument("--shift-calendar", action="store_true",
                   help="advance calendar features by one hour (requires --calendar)")
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--out", default="results")
    p.add_argument("--plots", action="store_true", help="save loss and forecast figures per fold")
    return p.parse_args()


def main():
    args = parse_args()
    if args.shift_calendar and not args.calendar:
        sys.exit("--shift-calendar requires --calendar")

    # Seeds are fixed once, before anything else, exactly as in the original experiments
    set_global_determinism(config.SEED)

    from tensorflow import keras            # imported after the seeds are set
    from src.metrics import compute_metrics, summarise
    from src.models.lstm import build_lstm_model
    from src.sequences import create_dataset
    from src.utils import run_name, save_fold_outputs

    # ---- data and input columns -------------------------------------------
    df = load_data(args.data)
    feature_cols = list(config.SCENARIOS[args.scenario])
    if args.calendar:
        df = add_calendar_features(df)
        if args.shift_calendar:
            # Advance the calendar by one hour: the last step (k = t) then carries the
            # target-hour calendar c(t+1), as in the Transformer decoder token (known in advance)
            df[config.CALENDAR_COLS] = df[config.CALENDAR_COLS].shift(-1)
            df = df.dropna()   # removes only the last hour, whose shifted calendar is undefined
        feature_cols += config.CALENDAR_COLS
    ordered_cols = [config.TARGET] + feature_cols      # load first, then exogenous, then calendar

    name = run_name("lstm", args.scenario, args.calendar, args.shift_calendar)
    out_dir = os.path.join(args.out, name)
    print(f"Run: {name} | inputs per time step: {ordered_cols}")

    # ---- rolling-window cross-validation -----------------------------------
    fold_results = []
    for fold, tr, va, te in rolling_folds(len(df)):
        print(f"\n{'=' * 50}\nLSTM FOLD {fold}\n{'=' * 50}")
        train_df, val_df, test_df, t_scaler = scale_fold(
            df.iloc[tr][ordered_cols], df.iloc[va][ordered_cols], df.iloc[te][ordered_cols],
            feature_cols)

        X_train, y_train = create_dataset(train_df.values, train_df[config.TARGET].values)
        X_val, y_val = create_dataset(val_df.values, val_df[config.TARGET].values)
        X_test, y_test = create_dataset(test_df.values, test_df[config.TARGET].values)

        model = build_lstm_model((X_train.shape[1], X_train.shape[2]), config.LSTM_UNITS[args.scenario])
        callbacks = [keras.callbacks.EarlyStopping(patience=config.PATIENCE, restore_best_weights=True)]

        start = time.time()
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                            callbacks=callbacks, verbose=2)
        print(f"Training time: {(time.time() - start) / 60:.2f} min")

        # Forecasts back to MW
        preds = t_scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
        actuals = t_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

        res = compute_metrics(actuals, preds)
        res["fold"] = fold
        fold_results.append(res)
        print(f"Fold {fold}: MAPE {res['MAPE']:.2f}% | R2 {res['R2']:.4f}")

        save_fold_outputs(out_dir, fold, actuals, preds, history)
        if args.plots:
            from src.plots import save_fold_plots
            save_fold_plots(history, actuals, preds, os.path.join(out_dir, "figures"), fold, "LSTM")

    summary = summarise(f"LSTM | {name}", fold_results)
    summary.to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)


if __name__ == "__main__":
    main()
