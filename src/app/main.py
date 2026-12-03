from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr
from src.serving.inference import predict

# Initialize fastapi application
app = FastAPI(
    title='Telco Churn Prediction API',
    description='API for predicting customer churn in the Telco dataset',
    version='1.0.0'
)

# health check
@app.get("/")
def root():
    return {"status": "ok"}

# Request DataSchema
class CustomerData(BaseModel):

    # Demographics
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str

    # Phone Service
    PhoneService: str
    MultipleLines: str

    # Internet Service
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    # Account Information
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    # Numeric feautes
    tenure: int
    MonthlyCharges: float
    TotalCharges: float

# Prediction API Endpoint
@app.post("/predict")
def get_prediction(data: CustomerData):
    try:
        result = predict(data.dict())
        return {"prediction": result}
    except Exception as e:
        return {"error": str(e)}
    

## GRADIO Web Interface

