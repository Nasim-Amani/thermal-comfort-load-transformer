"""
Transformer experiments (Tables 5 and 6).

Examples (run from the repository root):
    python experiments/run_transformer.py --scenario indices              # Table 5, Indices
    python experiments/run_transformer.py --scenario indices --calendar   # Table 6, Indices + Calendar (proposed model)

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
    p = argparse.ArgumentParser(description="Rolling-window evaluation of the Transformer.")
    p.add_argument("--scenario", choices=config.SCENARIOS.keys(), required=True)
    p.add_argument("--calendar", action="store_true", help="add harmonic calendar features")
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--out", default="results")
    p.add_argument("--plots", action="store_true", help="save loss and forecast figures per fold")
    return p.parse_args()


def main():
    args = parse_args()

    # Seeds are fixed once, before anything else, exactly as in the original experiments
    set_global_determinism(config.SEED)

    from tensorflow import keras            # imported after the seeds are set
    from src.metrics import compute_metrics, summarise
    from src.models.transformer import build_transformer_model
    from src.sequences import prepare_tensors
    from src.utils import run_name, save_fold_outputs

    # ---- data and input columns -------------------------------------------
    df = load_data(args.data)
    exog_cols = list(config.SCENARIOS[args.scenario])
    feature_cols = exog_cols + (config.CALENDAR_COLS if args.calendar else [])
    if args.calendar:
        df = add_calendar_features(df)
    ordered_cols = [config.TARGET] + feature_cols

    # Columns replaced by their value at hour t in the decoder token (everything except the calendar)
    shift_cols = [config.TARGET] + exog_cols

    name = run_name("transformer", args.scenario, args.calendar)
    out_dir = os.path.join(args.out, name)
    print(f"Run: {name} | inputs per time step: {ordered_cols}")

    # ---- rolling-window cross-validation -----------------------------------
    fold_results = []
    for fold, tr, va, te in rolling_folds(len(df)):
        print(f"\n{'=' * 50}\nTRANSFORMER FOLD {fold}\n{'=' * 50}")
        train_df, val_df, test_df, t_scaler = scale_fold(
            df.iloc[tr][ordered_cols], df.iloc[va][ordered_cols], df.iloc[te][ordered_cols],
            feature_cols)

        src_train, trg_train, y_train = prepare_tensors(train_df, shift_cols)
        src_val, trg_val, y_val = prepare_tensors(val_df, shift_cols)
        src_test, trg_test, y_test = prepare_tensors(test_df, shift_cols)

        model = build_transformer_model(
            input_shape=(src_train.shape[1], src_train.shape[2]),
            target_shape=(trg_train.shape[1], trg_train.shape[2]),
            **config.TRANSFORMER_PARAMS[args.scenario])
        callbacks = [keras.callbacks.EarlyStopping(patience=config.PATIENCE, restore_best_weights=True)]

        start = time.time()
        history = model.fit([src_train, trg_train], y_train,
                            validation_data=([src_val, trg_val], y_val),
                            epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                            callbacks=callbacks, verbose=2)
        print(f"Training time: {(time.time() - start) / 60:.2f} min")

        # Forecasts back to MW
        preds = t_scaler.inverse_transform(model.predict([src_test, trg_test], verbose=0).reshape(-1, 1)).ravel()
        actuals = t_scaler.inverse_transform(y_test.numpy().reshape(-1, 1)).ravel()

        res = compute_metrics(actuals, preds)
        res["fold"] = fold
        fold_results.append(res)
        print(f"Fold {fold}: MAPE {res['MAPE']:.2f}% | R2 {res['R2']:.4f}")

        save_fold_outputs(out_dir, fold, actuals, preds, history)
        if args.plots:
            from src.plots import save_fold_plots
            save_fold_plots(history, actuals, preds, os.path.join(out_dir, "figures"), fold, "Transformer")

    summary = summarise(f"Transformer | {name}", fold_results)
    summary.to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False)


if __name__ == "__main__":
    main()
