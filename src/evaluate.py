import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import TARGET_COLS, build_preprocessor, load_data, split_features_target
except ImportError:
    from preprocessing import TARGET_COLS, build_preprocessor, load_data, split_features_target


def evaluate_model(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Train on train split and evaluate on test split."""
    df = load_data()
    X, y = split_features_target(df, TARGET_COLS)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessor(X_train)
    model = Pipeline(
        [
            ("prep", preprocessor),
            ("reg", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics: dict[str, dict[str, float]] = {}
    for i, col in enumerate(TARGET_COLS):
        metrics[col] = {
            "mae": float(mean_absolute_error(y_test[col], pred[:, i])),
            "rmse": float(np.sqrt(mean_squared_error(y_test[col], pred[:, i]))),
            "r2": float(r2_score(y_test[col], pred[:, i])),
        }

    metrics["average"] = {
        "mae": float(np.mean([metrics[col]["mae"] for col in TARGET_COLS])),
        "rmse": float(np.mean([metrics[col]["rmse"] for col in TARGET_COLS])),
        "r2": float(np.mean([metrics[col]["r2"] for col in TARGET_COLS])),
    }

    result_df = pd.DataFrame(index=y_test.index)
    for i, col in enumerate(TARGET_COLS):
        result_df[f"actual_{col}"] = y_test[col]
        result_df[f"pred_{col}"] = pred[:, i]
        result_df[f"error_{col}"] = result_df[f"actual_{col}"] - result_df[f"pred_{col}"]

    return metrics, result_df


def save_evaluation_outputs(
    metrics: dict[str, dict[str, float]],
    result_df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save evaluation summary and detailed predictions."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / "model"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "evaluation_metrics.json"
    details_path = output_dir / "evaluation_details.csv"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    result_df.to_csv(details_path, index=False)

    return metrics_path, details_path


def print_metrics(metrics: dict[str, dict[str, float]]) -> None:
    for subject, values in metrics.items():
        print(
            f"{subject}: "
            f"MAE={values['mae']:.3f}, "
            f"RMSE={values['rmse']:.3f}, "
            f"R2={values['r2']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate linear regression model on holdout split.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio. Default: 0.2")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed. Default: 42")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save evaluation outputs. Default: model/",
    )
    args = parser.parse_args()

    metrics, result_df = evaluate_model(test_size=args.test_size, random_state=args.random_state)
    print_metrics(metrics)
    metrics_path, details_path = save_evaluation_outputs(
        metrics=metrics,
        result_df=result_df,
        output_dir=args.output_dir,
    )
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved detailed predictions: {details_path}")


if __name__ == "__main__":
    main()
