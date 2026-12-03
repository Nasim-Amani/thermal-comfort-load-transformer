"""
Small helpers shared by the experiment scripts.
"""
import os

import numpy as np
import pandas as pd


def run_name(model, scenario, calendar, shift_calendar=False):
    """Folder name for one experiment, e.g. 'transformer_indices_cal'."""
    name = f"{model}_{scenario}"
    if calendar:
        name += "_cal"
    if shift_calendar:
        name += "_shifted"
    return name


def save_fold_outputs(out_dir, fold, actuals, preds, history=None):
    """Save test-window actuals and forecasts (MW) and the loss history of one fold."""
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"actual": np.ravel(actuals), "forecast": np.ravel(preds)}).to_csv(
        os.path.join(out_dir, f"predictions_fold{fold}.csv"), index=False)
    if history is not None:
        pd.DataFrame(history.history).to_csv(os.path.join(out_dir, f"history_fold{fold}.csv"), index=False)
