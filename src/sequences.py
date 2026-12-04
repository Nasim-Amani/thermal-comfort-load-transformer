"""Build 24-hour input sequences (hours t-23 ... t) with hour t+1 as target."""
import numpy as np
import tensorflow as tf

from src import config


def create_dataset(X_data, y_data, time_steps=config.LOOKBACK):
    """LSTM samples: X_t = [x_(t-23), ..., x_t], target L_(t+1)."""
    Xs, ys = [], []
    for i in range(len(X_data) - time_steps):
        Xs.append(X_data[i:(i + time_steps)])
        ys.append(y_data[i + time_steps])
    return np.array(Xs), np.array(ys)


def prepare_tensors(data_window, shift_cols, target_col=config.TARGET,
                    enc_seq_len=config.LOOKBACK, dec_seq_len=1):
    """Transformer samples: encoder input X_t, decoder token z_(t+1), target L_(t+1)."""
    seq_len = enc_seq_len + dec_seq_len
    hist_col_idx = [data_window.columns.get_loc(col) for col in shift_cols]
    load_idx = data_window.columns.get_loc(target_col)
    data_array = data_window.values

    src_list, trg_list, trg_y_list = [], [], []
    for s in range(len(data_array) - seq_len + 1):
        window = data_array[s:s + seq_len]

        # 1. Encoder input: the 24-hour history x_(t-23) ... x_t
        src_list.append(window[:enc_seq_len])

        # 2. Decoder token z_(t+1) = (L_t, m_t, c_(t+1)): load and exogenous inputs are
        #    taken at hour t; only the calendar (known in advance) belongs to hour t+1
        future_row = window[enc_seq_len:enc_seq_len + dec_seq_len].copy()
        future_row[0, hist_col_idx] = window[enc_seq_len - 1, hist_col_idx]
        trg_list.append(future_row)

        # 3. Target: load at hour t+1
        trg_y_list.append(window[enc_seq_len:enc_seq_len + dec_seq_len, load_idx:load_idx + 1])

    return (tf.convert_to_tensor(src_list, dtype=tf.float32),
            tf.convert_to_tensor(trg_list, dtype=tf.float32),
            tf.convert_to_tensor(trg_y_list, dtype=tf.float32))
