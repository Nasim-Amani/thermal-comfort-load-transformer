"""
Optional per-fold figures: loss curves, full test-window forecast, zoomed forecast.
"""
import os

import matplotlib
matplotlib.use("Agg")   # save figures without opening windows
import matplotlib.pyplot as plt


def save_fold_plots(history, actuals, preds, out_dir, fold, model_name, zoom=(1000, 1500)):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Training vs validation loss
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{model_name} Loss Convergence - Fold {fold}")
    plt.ylabel("Loss (MSE)")
    plt.xlabel("Epoch")
    plt.legend(loc="upper right")
    plt.savefig(os.path.join(out_dir, f"loss_fold{fold}.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Actual vs predicted, full test window
    plt.figure(figsize=(15, 6))
    plt.plot(actuals, color="blue", label="Actual Load")
    plt.plot(preds, color="red", alpha=0.8, label="Predicted Load")
    plt.title(f"{model_name} Load Forecasting (Full Test Window) - Fold {fold}")
    plt.ylabel("Load (MW)")
    plt.xlabel("Time Step (Hours)")
    plt.legend()
    plt.savefig(os.path.join(out_dir, f"forecast_fold{fold}.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Zoomed-in view
    a, b = zoom
    plt.figure(figsize=(15, 6))
    plt.plot(actuals[a:b], color="blue", label="Actual Load")
    plt.plot(preds[a:b], color="red", alpha=0.8, label="Predicted Load")
    plt.title(f"{model_name} Load Forecasting Zoomed (Steps {a} to {b}) - Fold {fold}")
    plt.ylabel("Load (MW)")
    plt.xlabel("Time Step (Hours)")
    plt.legend()
    plt.savefig(os.path.join(out_dir, f"forecast_zoom_fold{fold}.pdf"), dpi=300, bbox_inches="tight")
    plt.close()
