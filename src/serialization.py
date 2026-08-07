import joblib


def save_object(obj, path: str) -> None:

    joblib.dump(obj, path)


def load_object(path: str):

    return joblib.load(path)