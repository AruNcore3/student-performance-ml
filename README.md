# Student Performance ML

Linear Regression project to predict three subjects:
- `math_score`
- `science_score`
- `english_score`

## Project Structure

```text
student-performance-ml/
  api/
    app.py
  data/
    student_file.csv
    data.py
  model/
    model.pkl
  src/
    preprocessing.py
    train.py
    predict.py
  requirements.txt
```

## 1. Setup

From inside `student-performance-ml`:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Train Model

```bash
python src/train.py
```

This will:
- load data from `data/student_file.csv`
- preprocess categorical and numeric features
- train a multi-output linear regression model
- save model to `model/model.pkl`
- print MAE, RMSE, and R2 for each subject

## 3. Predict from Script

Run default sample prediction:

```bash
python src/predict.py
```

Predict from input file:

```bash
python src/predict.py --input data/input.json
```

Save predictions:

```bash
python src/predict.py --input data/input.json --output model/predictions.csv
```

Strict schema mode (fails on extra input columns):

```bash
python src/predict.py --input data/input.json --strict-schema
```

Supported input/output formats: `.json`, `.csv`

## 4. Run API

Start server from inside `student-performance-ml`:

```bash
uvicorn api.app:app --reload
```

Available endpoints:
- `GET /health`
- `POST /predict`

Swagger docs:
- `http://127.0.0.1:8000/docs`

## 5. Example API Request

`POST /predict`

```json
{
  "rows": [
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
      "study_method": "group"
    }
  ]
}
```

Example response:

```json
{
  "predictions": [
    {
      "math_score": 64.44,
      "science_score": 64.34,
      "english_score": 64.29
    }
  ]
}
```
