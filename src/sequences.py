"""
Turn a (scaled) data window into model inputs.

Both functions build samples with a one-hour stride inside a single partition,
so each sample uses hours t-23 ... t as input and hour t+1 as target.
"""
import numpy as np
import tensorflow as tf

from src import config


def create_dataset(X_data, y_data, time_steps=config.LOOKBACK):
    """
    LSTM samples.

    X: rows i ... i+23 (all input columns)   ->   y: target at row i+24
    """
    Xs, ys = [], []
    for i in range(len(X_data) - time_steps):
        Xs.append(X_data[i:(i + time_steps)])
        ys.append(y_data[i + time_steps])
    return np.array(Xs), np.array(ys)


def prepare_tensors(data_window, shift_cols, target_col=config.TARGET,
                    enc_seq_len=config.LOOKBACK, dec_seq_len=1):
    """
    Transformer samples (encoder input, decoder token, target).

    encoder input : rows t-23 ... t (all columns)
    decoder token : row t+1, where every column in `shift_cols` (load and weather)
                    is overwritten with its value at hour t. Only the calendar
                    columns, which are known in advance, keep their t+1 values.
    target        : load at hour t+1
    """
    seq_len = enc_seq_len + dec_seq_len
    hist_col_idx = [data_window.columns.get_loc(col) for col in shift_cols]
    load_idx = data_window.columns.get_loc(target_col)
    data_array = data_window.values

    src_list, trg_list, trg_y_list = [], [], []
    for s in range(len(data_array) - seq_len + 1):
        window = data_array[s:s + seq_len]

        # 1. Encoder input: the 24-hour history
        src_list.append(window[:enc_seq_len])

        # 2. Decoder token: target-hour row with load/weather replaced by their values at t
        future_row = window[enc_seq_len:enc_seq_len + dec_seq_len].copy()
        future_row[0, hist_col_idx] = window[enc_seq_len - 1, hist_col_idx]
        trg_list.append(future_row)

        # 3. Target: load at t+1
        trg_y_list.append(window[enc_seq_len:enc_seq_len + dec_seq_len, load_idx:load_idx + 1])

    return (tf.convert_to_tensor(src_list, dtype=tf.float32),
            tf.convert_to_tensor(trg_list, dtype=tf.float32),
            tf.convert_to_tensor(trg_y_list, dtype=tf.float32))
