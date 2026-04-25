import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
    from src.preprocessing import TARGET_COLS
except ImportError:
    from preprocessing import TARGET_COLS


def load_model(model_path: str | Path | None = None):
    if model_path is None:
        model_path = Path(__file__).resolve().parents[1] / "model" / "model.pkl"
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    return joblib.load(model_path)


def predict_scores(
    input_rows: list[dict[str, Any]],
    model_path: str | Path | None = None,
    allow_extra_cols: bool = True,
) -> pd.DataFrame:
    if not input_rows:
        raise ValueError("Input rows cannot be empty.")

    model = load_model(model_path)
    X_new = pd.DataFrame(input_rows)

    expected_cols = list(model.named_steps["prep"].feature_names_in_)
    missing_cols = sorted(set(expected_cols) - set(X_new.columns))
    if missing_cols:
        raise ValueError(f"Missing columns for prediction: {missing_cols}")

    if not allow_extra_cols:
        extra_cols = sorted(set(X_new.columns) - set(expected_cols))
        if extra_cols:
            raise ValueError(f"Unexpected extra columns: {extra_cols}")

    X_new = X_new[expected_cols]
    predictions = model.predict(X_new)
    return pd.DataFrame(predictions, columns=TARGET_COLS)


def load_rows_from_file(input_path: str | Path) -> list[dict[str, Any]]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found at: {path}")

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            raise ValueError("JSON input must be an object or list of objects.")
        return payload

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path).to_dict(orient="records")

    raise ValueError("Unsupported input format. Use .json or .csv.")


def save_predictions(predictions: pd.DataFrame, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.suffix.lower() == ".csv":
        predictions.to_csv(output, index=False)
    elif output.suffix.lower() == ".json":
        predictions.to_json(output, orient="records", indent=2)
    else:
        raise ValueError("Unsupported output format. Use .csv or .json.")

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict student subject scores.")
    parser.add_argument("--input", type=str, help="Path to input file (.json or .csv).")
    parser.add_argument("--model", type=str, default=None, help="Path to model file.")
    parser.add_argument("--output", type=str, default=None, help="Path to output file (.csv or .json).")
    parser.add_argument("--strict-schema", action="store_true", help="Fail if input includes extra columns.")
    args = parser.parse_args()

    if args.input:
        rows = load_rows_from_file(args.input)
    else:
        rows = [
            {
                "age": 17,
                "gender": "female",
                "school_type": "public",
                "parent_education": "bachelor",
                "study_hours": 3.5,
                "attendance_percentage": 92,
                "internet_access": "yes",
                "travel_time": "short",
                "extra_activities": "yes",
                "study_method": "group",
            }
        ]

    result = predict_scores(rows, model_path=args.model, allow_extra_cols=not args.strict_schema)
    print(result)

    if args.output:
        saved_path = save_predictions(result, args.output)
        print(f"Saved predictions to: {saved_path}")


if __name__ == "__main__":
    main()
