from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLS = ["math_score", "science_score", "english_score"]
LEAKAGE_COLS = ["overall_score", "final_grade"]
IDENTIFIER_COLS = ["student_id"]


def load_data(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the student CSV file into a DataFrame."""
    if data_path is None:
        data_path = Path(__file__).resolve().parents[1] / "data" / "student_file.csv"
    return pd.read_csv(data_path)


def split_features_target(
    df: pd.DataFrame, target_cols: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into input features (X) and multi-output target (y)."""
    if target_cols is None:
        target_cols = TARGET_COLS
    missing_targets = [col for col in target_cols if col not in df.columns]
    if missing_targets:
        raise ValueError(
            f"Missing target column(s): {missing_targets}. "
            f"Available columns: {list(df.columns)}"
        )
    drop_cols = [*target_cols, *LEAKAGE_COLS, *IDENTIFIER_COLS]
    drop_cols = [col for col in drop_cols if col in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_cols]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing for numeric and categorical features."""
    cat_cols = X.select_dtypes(include=["object"]).columns
    num_cols = X.select_dtypes(exclude=["object"]).columns

    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
