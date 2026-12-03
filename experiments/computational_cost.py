"""
Computational cost of the proposed models (Table 8): parameters, model size, inference latency.

The models are built with the Indices + Calendar configuration. Parameters, size and
latency depend only on the architecture, not on the trained weights.
Latency is the median over repeated single-sample forecasts, after a warm-up call.

Examples (run from the repository root):
    python experiments/computational_cost.py
    python experiments/computational_cost.py --scenario indices --repeats 100
    python experiments/computational_cost.py --scenario indices --no-calendar
"""
import argparse
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

from src import config
from src.data import set_global_determinism


def parse_args():
    p = argparse.ArgumentParser(description="Parameters, model size and latency.")
    p.add_argument("--scenario", choices=config.SCENARIOS.keys(), default="indices")
    p.add_argument("--no-calendar", dest="calendar", action="store_false",
                   help="measure the models without calendar features")
    p.add_argument("--repeats", type=int, default=100, help="number of timed single-sample forecasts")
    return p.parse_args()


def median_latency_ms(predict_fn, repeats):
    predict_fn()                                   # warm-up (first call is slow in TensorFlow)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def main():
    args = parse_args()
    set_global_determinism(config.SEED)

    from src.models.lstm import build_lstm_model
    from src.models.transformer import build_transformer_model

    n_features = 1 + len(config.SCENARIOS[args.scenario]) + (len(config.CALENDAR_COLS) if args.calendar else 0)
    x_seq = np.random.rand(1, config.LOOKBACK, n_features).astype("float32")   # one 24-hour window
    x_tok = np.random.rand(1, 1, n_features).astype("float32")                 # one decoder token

    lstm = build_lstm_model((config.LOOKBACK, n_features), config.LSTM_UNITS[args.scenario])
    transformer = build_transformer_model((config.LOOKBACK, n_features), (1, n_features),
                                          **config.TRANSFORMER_PARAMS[args.scenario])

    print(f"Hardware: {platform.processor() or platform.machine()} | {platform.platform()}")
    print(f"Configuration: {args.scenario}{' + calendar' if args.calendar else ''} ({n_features} inputs per step)\n")
    print(f"{'Metric':<28}{'LSTM':>15}{'Transformer':>15}")

    p_l, p_t = lstm.count_params(), transformer.count_params()
    size_l, size_t = p_l * 4 / 1024 ** 2, p_t * 4 / 1024 ** 2          # float32 weights, in MB
    lat_l = median_latency_ms(lambda: lstm.predict(x_seq, verbose=0), args.repeats)
    lat_t = median_latency_ms(lambda: transformer.predict([x_seq, x_tok], verbose=0), args.repeats)

    print(f"{'Parameters':<28}{p_l:>15,}{p_t:>15,}")
    print(f"{'Model size (MB)':<28}{size_l:>15.3f}{size_t:>15.3f}")
    print(f"{'Single-step latency (ms)':<28}{lat_l:>15.2f}{lat_t:>15.2f}")
    print(f"\nLatency = median of {args.repeats} single-sample forecasts (model.predict).")


if __name__ == "__main__":
    main()
