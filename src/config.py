"""
Central configuration for all experiments.

Every setting used in the paper lives here, so the experiment scripts
never hard-code numbers. Change a value once and every script follows.
"""

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
DATA_PATH = "data/all_features_clean_updated.csv"   # see data/README.md
DATETIME_COL = "DateTime"
TARGET = "Load"

# Harmonic calendar features (Eq. 16 in the paper): sin/cos of hour, day of week, month
CALENDAR_COLS = [
    "Hour_sin", "Hour_cos",
    "DayOfWeek_sin", "DayOfWeek_cos",
    "Month_sin", "Month_cos",
]

# Exogenous variables of each input scenario (the historical load is always included).
# The column order matches the original experiments, so results reproduce exactly.
SCENARIOS = {
    "indices": ["DI_temp", "WC_temp"],
    "trw":     ["Temperature", "Wind Speed", "Relative Humidity"],
    "all":     ["DI_temp", "WC_temp", "Temperature", "Wind Speed", "Relative Humidity"],
}

# ---------------------------------------------------------------------------
# Forecasting set-up: 24-hour look-back, one-hour-ahead target
# ---------------------------------------------------------------------------
LOOKBACK = 24

# ---------------------------------------------------------------------------
# Rolling-window cross-validation (hours)
# ---------------------------------------------------------------------------
TRAIN_SIZE = 17520   # two years
VAL_SIZE = 2190      # three months
TEST_SIZE = 2190     # three months
STEP_SIZE = 1460     # shift between folds  -> four folds on the three-year dataset

# ---------------------------------------------------------------------------
# Training (deep models)
# ---------------------------------------------------------------------------
EPOCHS = 70
BATCH_SIZE = 128
PATIENCE = 10        # early stopping on validation loss, best weights restored

# ---------------------------------------------------------------------------
# Optimal hyperparameters found by Random Search (Tables 3 and 4).
# The calendar-enhanced runs reuse the configuration of the same scenario.
# ---------------------------------------------------------------------------
LSTM_UNITS = {
    "indices": [87, 93],
    "trw":     [74, 107, 16],
    "all":     [97, 58, 26, 82, 124],
}

TRANSFORMER_PARAMS = {
    #            N encoder = N decoder layers, d_model, heads, feed-forward dim, dropout
    "indices": dict(num_layers=2, embedding_dim=170, num_heads=6, fully_connected_dim=160, dropout_rate=0.0),
    "trw":     dict(num_layers=3, embedding_dim=190, num_heads=2, fully_connected_dim=140, dropout_rate=0.1),
    "all":     dict(num_layers=3, embedding_dim=190, num_heads=2, fully_connected_dim=220, dropout_rate=0.1),
}
