import pandas as pd
import numpy as np
from typing import Tuple
from sklearn.preprocessing import StandardScaler


def split_features_target(
    df: pd.DataFrame,
    target: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataset into features and target.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    target : str
        Name of the target column.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        Features (X) and target (y).
    """
    X = df.drop(columns=[target])
    y = df[target]

    return X, y

class FeatureScaler:
    """
    Feature scaler using StandardScaler.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()

    def fit(self, X: pd.DataFrame) -> None:
        self.scaler.fit(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(X)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.fit_transform(X)
