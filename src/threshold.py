import numpy as np


def apply_threshold(
    y_proba: np.ndarray,
    threshold: float
) -> np.ndarray:
    return (y_proba >= threshold).astype(int)
