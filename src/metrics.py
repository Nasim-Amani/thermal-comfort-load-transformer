"""
Evaluation metrics (Eqs. 21-22) and fold summaries.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(actual, pred):
    """MAPE (%), MAE, MSE and R² on the original scale (MW)."""
    actual = np.asarray(actual).ravel()
    pred = np.asarray(pred).ravel()
    return dict(
        MAPE=np.mean(np.abs((actual - pred) / actual)) * 100,
        MAE=mean_absolute_error(actual, pred),
        MSE=mean_squared_error(actual, pred),
        R2=r2_score(actual, pred),
    )


def summarise(name, fold_results):
    """Print per-fold results and mean ± SD (population SD over folds, as in the paper)."""
    r = pd.DataFrame(fold_results)
    print(f"\n=== {name} ===")
    print(r.round(4).to_string(index=False))
    for m in ["MAPE", "MAE", "MSE", "R2"]:
        unit = "%" if m == "MAPE" else ""
        print(f"Average {m}: {r[m].mean():.4f}{unit} ± {r[m].std(ddof=0):.4f}{unit}")
    return r
