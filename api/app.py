from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from src.predict import predict_scores
except ImportError:
    import sys

    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.predict import predict_scores


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of student records with the same feature keys used during training.",
    )


app = FastAPI(title="Student Performance Prediction API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, list[dict[str, float]]]:
    try:
        prediction_df = predict_scores(request.rows)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="Model file not found. Train the model first.") from exc
    return {"predictions": prediction_df.to_dict(orient="records")}
