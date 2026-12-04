"""RS of the Transformer HPs."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from src import config
from src.data import load_data, rolling_folds, scale_fold, set_global_determinism


def parse_args():
    p = argparse.ArgumentParser(description="Random Search of the Transformer hyperparameters.")
    p.add_argument("--scenario", choices=config.SCENARIOS.keys(), required=True)
    p.add_argument("--data", required=True, help="path to the dataset CSV")
    p.add_argument("--trials", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    set_global_determinism(config.SEED)

    import keras_tuner as kt
    from tensorflow import keras
    from src.models.transformer import build_transformer_model
    from src.sequences import prepare_tensors

    # Search on the training and validation windows of the first fold
    df = load_data(args.data)
    feature_cols = list(config.SCENARIOS[args.scenario])
    cols = [config.TARGET] + feature_cols
    shift_cols = cols                       # decoder token: load and exogenous inputs at hour t
    _, tr, va, _ = next(rolling_folds(len(df)))
    train_df, val_df, _, _ = scale_fold(df.iloc[tr][cols], df.iloc[va][cols], df.iloc[va][cols], feature_cols)

    src_train, trg_train, y_train = prepare_tensors(train_df, shift_cols)
    src_val, trg_val, y_val = prepare_tensors(val_df, shift_cols)

    def build_model(hp):
        # Search space: encoder/decoder layers, d_model, attention heads, FFN neurons, dropout (0 = off)
        return build_transformer_model(
            input_shape=tuple(src_train.shape[1:]),
            target_shape=tuple(trg_train.shape[1:]),
            num_layers=hp.Int("num_layers", 2, 5),
            embedding_dim=hp.Int("embedding_dim", 170, 250, step=20),
            num_heads=hp.Int("num_heads", 2, 7),
            fully_connected_dim=hp.Int("fully_connected_dim", 140, 220, step=20),
            dropout_rate=hp.Float("dropout_rate", 0.0, 0.5, step=0.1))

    tuner = kt.RandomSearch(build_model, objective="val_loss", max_trials=args.trials,
                            seed=config.SEED, directory="rs_transformer",
                            project_name=args.scenario, overwrite=True)
    tuner.search([src_train, trg_train], y_train, validation_data=([src_val, trg_val], y_val),
                 epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                 callbacks=[keras.callbacks.EarlyStopping(patience=5)], verbose=2)

    best = tuner.get_best_hyperparameters(1)[0]
    print(f"\nBest for {args.scenario}: layers = {best.get('num_layers')}, "
          f"d_model = {best.get('embedding_dim')}, heads = {best.get('num_heads')}, "
          f"FFN = {best.get('fully_connected_dim')}, dropout = {best.get('dropout_rate')}")


if __name__ == "__main__":
    main()