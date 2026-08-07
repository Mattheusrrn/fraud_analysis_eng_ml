from typing import Optional
import numpy as np
from sklearn.base import BaseEstimator


class FraudModel:


    def __init__(self, model: BaseEstimator) -> None:
        self.model = model

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]
