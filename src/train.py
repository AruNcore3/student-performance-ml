from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.preprocessing import TARGET_COLS, build_preprocessor, load_data, split_features_target
except ImportError:
    from preprocessing import TARGET_COLS, build_preprocessor, load_data, split_features_target


def train_model(random_state: int = 42, test_size: float = 0.2) -> tuple[Pipeline, dict[str, dict[str, float]]]:
    """Train multi-output linear regression and return model with per-target metrics."""
    df = load_data()
    X, y = split_features_target(df, TARGET_COLS)

    preprocessor = build_preprocessor(X)
    model = Pipeline(
        [
            ("prep", preprocessor),
            ("reg", LinearRegression()),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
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
    return model, metrics


def save_model(model: Pipeline, output_path: str | Path | None = None) -> Path:
    """Save trained pipeline to disk."""
    if output_path is None:
        output_path = Path(__file__).resolve().parents[1] / "model" / "model.pkl"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


if __name__ == "__main__":
    model, metrics = train_model()
    model_path = save_model(model)
    print(f"Model saved to: {model_path}")
    for subject, values in metrics.items():
        print(
            f"{subject}: "
            f"MAE={values['mae']:.3f}, "
            f"RMSE={values['rmse']:.3f}, "
            f"R2={values['r2']:.3f}"
        )
