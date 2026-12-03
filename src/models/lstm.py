"""
Stacked LSTM for one-hour-ahead load forecasting.
"""
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential


def build_lstm_model(input_shape, units):
    """
    input_shape : (24, n_features)
    units       : neurons per LSTM layer
    """
    model = Sequential()
    if len(units) > 1:
        model.add(LSTM(units=units[0], input_shape=input_shape, return_sequences=True))
        for u in units[1:-1]:
            model.add(LSTM(units=u, return_sequences=True))
        model.add(LSTM(units=units[-1]))
        model.add(Dense(units=1))
    else:
        model.add(LSTM(units=units[0], input_shape=input_shape))
        model.add(Dense(units=1, activation="linear"))

    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mean_squared_error", metrics=["mse"])
    return model
