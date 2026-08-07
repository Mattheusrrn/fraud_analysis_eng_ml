from typing import Dict
import numpy as np

from src.model import FraudModel
from src.threshold import apply_threshold
from src.cost import compute_cost


def run_pipeline(
    model: FraudModel,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float,
    cost_fn: float,
    cost_fp: float
) -> Dict[str, float]:
    y_proba = model.predict_proba(X)
    y_pred = apply_threshold(y_proba, threshold)

    return compute_cost(
        y_true=y,
        y_pred=y_pred,
        cost_fn=cost_fn,
        cost_fp=cost_fp
    )
