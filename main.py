import logging
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
    THRESHOLD,
    COST_FN,
    COST_FP,
    MODEL_OUTPUT_PATH,
    SCALER_OUTPUT_PATH
)

from src.data import load_data
from src.features import split_features_target, FeatureScaler
from src.training import build_random_forest
from src.pipeline import run_pipeline
from src.serialization import save_object


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def main() -> None:

    logger.info("Starting fraud detection pipeline")

    df = load_data(DATA_PATH)

    X, y = split_features_target(
        df=df,
        target=TARGET_COLUMN
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    scaler = FeatureScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_random_forest(
        random_state=RANDOM_STATE
    )

    model.fit(
        X_train_scaled,
        y_train
    )

    results = run_pipeline(
        model=model,
        X=X_test_scaled,
        y=y_test,
        threshold=THRESHOLD,
        cost_fn=COST_FN,
        cost_fp=COST_FP
    )

    Path("models").mkdir(
        parents=True,
        exist_ok=True
    )

    save_object(
        model,
        MODEL_OUTPUT_PATH
    )

    save_object(
        scaler,
        SCALER_OUTPUT_PATH
    )

    for key, value in results.items():
        logger.info(f"{key}: {value}")

    logger.info("Pipeline execution completed successfully")


if __name__ == "__main__":
    main()
