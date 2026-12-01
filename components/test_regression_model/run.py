#!/usr/bin/env python
"""
This step takes the best model, tagged with the "prod" tag, and tests it against the test dataset
"""
import argparse
import logging
import os
import wandb
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from wandb_utils.log_artifact import log_artifact
from metrics import compare_mae


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):

    run = wandb.init(job_type="test_model")
    run.config.update(args)

    logger.info("Downloading artifacts")
    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact
    model_artifact = run.use_artifact(args.mlflow_model)
    validation_mae = model_artifact.metadata.get("validation_mae")
    if validation_mae is None:
        run.finish(exit_code=1)
        raise ValueError(
            "The selected model artifact has no validation_mae metadata. "
            "Retrain the model with the current pipeline before evaluating the test set."
        )
    model_local_path = model_artifact.download()

    # Download test dataset
    test_dataset_dir = run.use_artifact(args.test_dataset).download(
        root=os.path.join("artifacts", args.test_dataset.replace(":", "_"))
    )
    test_dataset_path = os.path.join(test_dataset_dir, "test_data.csv")

    # Read test dataset
    X_test = pd.read_csv(test_dataset_path)
    y_test = X_test.pop("price")

    logger.info("Loading model and performing inference on test set")
    sk_pipe = mlflow.sklearn.load_model(model_local_path)
    y_pred = sk_pipe.predict(X_test)

    logger.info("Scoring")
    r_squared = sk_pipe.score(X_test, y_test)

    mae = mean_absolute_error(y_test, y_pred)

    logger.info(f"Score: {r_squared}")
    logger.info(f"MAE: {mae}")
    comparison = compare_mae(float(validation_mae), float(mae))
    logger.info(
        "Test MAE comparison: validation=%s, test=%s, delta=%s",
        comparison["validation_mae"],
        comparison["test_mae"],
        comparison["mae_delta_vs_validation"],
    )
    if "test_to_validation_mae_ratio" in comparison:
        logger.info("Test/validation MAE ratio: %s", comparison["test_to_validation_mae_ratio"])

    run.summary["r2"] = r_squared
    run.summary["mae"] = mae
    run.summary.update(comparison)
    run.finish()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Test the provided model against the test dataset")

    parser.add_argument(
        "--mlflow_model",
        type=str, 
        help="Input MLFlow model",
        required=True
    )

    parser.add_argument(
        "--test_dataset",
        type=str, 
        help="Test dataset",
        required=True
    )

    args = parser.parse_args()

    go(args)
