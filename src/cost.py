from typing import Dict
import numpy as np
from sklearn.metrics import confusion_matrix


def compute_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: float,
    cost_fp: float
) -> Dict[str, float]:

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    total_cost = fn * cost_fn + fp * cost_fp

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total_cost": total_cost
    }
