from pathlib import Path
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

app = FastAPI(title="Loan Approval Prediction API", version="1.0.0")

frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in frontend_origin.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model not found at {MODEL_PATH}. Run 'python train.py' before starting the API."
    )

saved = joblib.load(MODEL_PATH)
pipeline = saved["pipeline"]
FEATURES = saved["features"]

class LoanApplication(BaseModel):
    cibil_score: int = Field(..., ge=300, le=900)
    income_annum: int = Field(..., ge=0)
    loan_amount: int = Field(..., ge=0)
    loan_term: int = Field(..., ge=1)
    education: str
    self_employed: str

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict")
def predict(application: LoanApplication):
    payload = application.model_dump() if hasattr(application, "model_dump") else application.dict()
    payload["education"] = payload["education"].strip()
    payload["self_employed"] = payload["self_employed"].strip()

    if payload["education"] not in {"Graduate", "Not Graduate"}:
        raise HTTPException(status_code=422, detail="education must be Graduate or Not Graduate")
    if payload["self_employed"] not in {"Yes", "No"}:
        raise HTTPException(status_code=422, detail="self_employed must be Yes or No")

    try:
        row = pd.DataFrame([{feature: payload[feature] for feature in FEATURES}])
        prediction = str(pipeline.predict(row)[0])
        probabilities = pipeline.predict_proba(row)[0]
        class_probabilities = {
            str(label): round(float(prob), 4)
            for label, prob in zip(pipeline.classes_, probabilities)
        }
        return {
            "prediction": prediction,
            "approved": prediction.lower() == "approved",
            "probabilities": class_probabilities,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
