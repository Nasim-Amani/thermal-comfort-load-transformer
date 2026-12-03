"""Settings used in all experiments."""

SEED = 42    # fixed for reproducibility

DATETIME_COL = "DateTime"
TARGET = "Load"

# Harmonic calendar features: sin/cos of hour, day of week and month
CALENDAR_COLS = [
    "Hour_sin", "Hour_cos",
    "DayOfWeek_sin", "DayOfWeek_cos",
    "Month_sin", "Month_cos",
]

# Exogenous inputs of each scenario (the historical load is always included)
SCENARIOS = {
    "indices": ["DI_temp", "WC_temp"],
    "trw":     ["Temperature", "Wind Speed", "Relative Humidity"],
    "all":     ["DI_temp", "WC_temp", "Temperature", "Wind Speed", "Relative Humidity"],
}

# 24-h look-back, one-hour-ahead forecast
LOOKBACK = 24

# Rolling-window cross-validation (hours)
TRAIN_SIZE = 17520   # two years
VAL_SIZE = 2190      # three months
TEST_SIZE = 2190     # three months
STEP_SIZE = 1460     # shift between folds (four folds)

# Training
EPOCHS = 70
BATCH_SIZE = 128
PATIENCE = 10        # early stopping on validation loss

# Hyperparameters selected by Random Search
LSTM_UNITS = {
    "indices": [87, 93],
    "trw":     [74, 107, 16],
    "all":     [97, 58, 26, 82, 124],
}

TRANSFORMER_PARAMS = {
    # layers (encoder = decoder), d_model, heads, feed-forward dim, dropout
    "indices": dict(num_layers=2, embedding_dim=170, num_heads=6, fully_connected_dim=160, dropout_rate=0.0),
    "trw":     dict(num_layers=3, embedding_dim=190, num_heads=2, fully_connected_dim=140, dropout_rate=0.1),
    "all":     dict(num_layers=3, embedding_dim=190, num_heads=2, fully_connected_dim=220, dropout_rate=0.1),
}
