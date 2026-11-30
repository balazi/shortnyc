import math


def compare_mae(validation_mae: float, test_mae: float) -> dict[str, float]:
    if not math.isfinite(validation_mae) or not math.isfinite(test_mae):
        raise ValueError("Validation and test MAE must be finite numbers")
    if validation_mae < 0 or test_mae < 0:
        raise ValueError("Validation and test MAE cannot be negative")

    comparison = {
        "validation_mae": validation_mae,
        "test_mae": test_mae,
        "mae_delta_vs_validation": test_mae - validation_mae,
    }
    if validation_mae > 0:
        comparison["test_to_validation_mae_ratio"] = test_mae / validation_mae
    return comparison
