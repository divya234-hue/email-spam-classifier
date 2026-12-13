from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.services.prediction import predict_email

app = FastAPI(
    title="Email Spam Classifier API",
    description="ML-powered Email Spam Detection API",
    version="1.0.0"
)

class EmailRequest(BaseModel):
    message: str = Field(min_length=1, max_length=50000)

@app.get("/")
def home():
    return {
        "message": "Email Spam Classifier API is running"
    }

@app.post("/predict")
def predict(request: EmailRequest):
    try:
        return predict_email(request.message)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )