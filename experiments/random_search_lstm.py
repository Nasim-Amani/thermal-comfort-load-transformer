"""Random Search of the LSTM hyperparameters."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from src import config
from src.data import load_data, rolling_folds, scale_fold, set_global_determinism


def parse_args():
    p = argparse.ArgumentParser(description="Random Search of the LSTM hyperparameters.")
    p.add_argument("--scenario", choices=config.SCENARIOS.keys(), required=True)
    p.add_argument("--data", required=True, help="path to the dataset CSV")
    p.add_argument("--trials", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    set_global_determinism(config.SEED)

    import keras_tuner as kt
    from tensorflow import keras
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from src.sequences import create_dataset

    # Search on the training and validation windows of the first fold
    df = load_data(args.data)
    feature_cols = list(config.SCENARIOS[args.scenario])
    cols = [config.TARGET] + feature_cols
    _, tr, va, _ = next(rolling_folds(len(df)))
    train_df, val_df, _, _ = scale_fold(df.iloc[tr][cols], df.iloc[va][cols], df.iloc[va][cols], feature_cols)

    X_train, y_train = create_dataset(train_df.values, train_df[config.TARGET].values)
    X_val, y_val = create_dataset(val_df.values, val_df[config.TARGET].values)

    def build_model(hp):
        # Search space: 2-5 layers, 16-128 units per layer, dropout on/off with rate 0.1-0.5
        num_layers = hp.Int("num_layers", 2, 5)
        units = [hp.Int(f"num_units_{i}", 16, 128) for i in range(num_layers)]
        use_dropout = hp.Boolean("use_dropout")
        dropout_rate = hp.Float("dropout_rate", 0.1, 0.5, step=0.1) if use_dropout else 0.0

        model = keras.Sequential()
        for i, u in enumerate(units):
            last = i == num_layers - 1
            if i == 0:
                model.add(LSTM(u, input_shape=X_train.shape[1:], return_sequences=not last))
            else:
                model.add(LSTM(u, return_sequences=not last))
            if use_dropout:
                model.add(Dropout(dropout_rate))
        model.add(Dense(1))
        model.compile(optimizer=keras.optimizers.Adam(), loss="mean_squared_error")
        return model

    tuner = kt.RandomSearch(build_model, objective="val_loss", max_trials=args.trials,
                            seed=config.SEED, directory="rs_lstm",
                            project_name=args.scenario, overwrite=True)
    tuner.search(X_train, y_train, validation_data=(X_val, y_val),
                 epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                 callbacks=[keras.callbacks.EarlyStopping(patience=5)], verbose=2)

    best = tuner.get_best_hyperparameters(1)[0]
    n = best.get("num_layers")
    print(f"\nBest for {args.scenario}: units = {[best.get(f'num_units_{i}') for i in range(n)]}, "
          f"dropout = {best.get('dropout_rate') if best.get('use_dropout') else 0.0}")


if __name__ == "__main__":
    main()