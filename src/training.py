from sklearn.ensemble import RandomForestClassifier
from src.model import FraudModel


def build_random_forest(random_state: int) -> FraudModel:

    model = FraudModel(
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=50,
            random_state=random_state,
            n_jobs=-1
        )
    )

    return model