# Thermal Comfort Indices + Transformer for One-Hour-Ahead Load Forecasting

Code for the paper **"Power Consumption Forecast Enhancement Using Transformer Model and Inclusion of Thermal Comfort Indices: A One-Hour-Ahead Case Study"** (N. Amani, A. Kokabi, G. Alipoor, R. A. Naghizadeh).

An encoder–decoder Transformer forecasts the electricity load of the next hour from the past 24 hours of load, the thermal comfort indices **Discomfort Index (DI)** and **Wind Chill Index (WCI)**, and harmonic calendar features. It is compared with an LSTM and with classical benchmarks (MLR, SARIMAX, Prophet) under an identical information set, using rolling-window cross-validation on hourly data from Washington, D.C. (1987–1990).

## Repository structure

```
├── data/
│   └── README.md               # data sources and expected CSV format
├── src/                        # shared code
│   ├── config.py               # all settings: folds, look-back, scenarios, hyperparameters
│   ├── data.py                 # loading, calendar encoding, rolling folds, fold-wise scaling
│   ├── sequences.py            # 24-hour input windows (LSTM) and encoder/decoder tensors (Transformer)
│   ├── metrics.py              # MAPE, MAE, MSE, R² and fold summaries
│   ├── plots.py                # optional per-fold figures
│   ├── utils.py                # saving forecasts and loss histories
│   └── models/
│       ├── lstm.py             # stacked LSTM
│       └── transformer.py      # encoder–decoder Transformer
├── experiments/                # one script per table
│   ├── run_lstm.py
│   ├── run_transformer.py
│   ├── run_benchmarks.py
    └── computational_cost.py

```

## Installation

Python 3.10 is recommended.

```bash
pip install -r requirements.txt
```


## Forecasting set-up

For a forecast origin *t*, every model predicts the load at hour *t*+1 from:

| Input | Hours |
|---|---|
| Load | *t*−23 … *t* |
| Exogenous variables of the scenario (e.g. DI, WCI) | *t*−23 … *t* |
| Harmonic calendar features (sin/cos of hour, day of week, month) | every input hour, plus the target hour *t*+1 (known in advance) |

No meteorological observation from hour *t*+1 is used.

**Rolling-window cross-validation:** 17,520 h training, 2,190 h validation, 2,190 h test, shifted by 1,460 h → four folds. Scaling parameters are fitted on the training window of each fold only.

**Input scenarios** (`--scenario`): `indices` (DI, WCI), `trw` (temperature, relative humidity, wind speed), `all` (all five). The historical load is included in every scenario.



## Reproducibility

Random seeds (Python, NumPy, TensorFlow) are fixed to 42 and deterministic TensorFlow operations are requested. Results were obtained with Python 3.10 and TensorFlow 2.19. Small numerical differences can still occur on other hardware or library versions.

<!-- TODO before release: add the Random Search script, the data-preparation script and the FLOPs measurement. -->

## Citation

If you use this code, please cite the paper (citation details will be added on publication).

## Contact

Nasim Amani: [GitHub](https://github.com/Nasim-Amani)
