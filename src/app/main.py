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
def gradio_interface(
        gender, Partner, Dependents, PhoneService, MultipleLines, 
        InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, 
        TechSupport, StreamingTV, StreamingMovies, Contract,
        PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
):
    
    data = {
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": int(tenure),
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges)
    }

    result = predict(data)
    return str(result)

demo = gr.Interface(
    fn = gradio_interface,
    inputs = [
        # Demographics
        gr.Dropdown(['Male', 'Female'], label="Gender", value='Male'),
        gr.Dropdown(['Yes', 'No'], label="Partner", value='No'),
        gr.Dropdown(['Yes', 'No'], label="Dependents", value='No'),

        # Phone Service
        gr.Dropdown(['Yes', 'No'], label="PhoneService", value='Yes'),
        gr.Dropdown(['Yes', 'No', 'No phone service'], label="MultipleLines", value='No'),

        # Internet service
        gr.Dropdown(['DSL', 'Fiber optic', 'No'], label="InternetService", value='DSL'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Online Security", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Online Backup", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Device Protection", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Tech Support", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Streaming TV", value='No'),
        gr.Dropdown(['Yes', 'No', 'No internet service'], label="Streaming Movies", value='No'),

        # Contract and Billing
        gr.Dropdown(['Month-to-month', 'One year', 'Two year'], label="Contract", value='Month-to-month'),
        gr.Dropdown(['Yes', 'No'], label="Paperless Billing", value='Yes'),
        gr.Dropdown([
            'Electronic check', 'Mailed check', 
            'Bank transfer (automatic)', 'Credit card (automatic)'
            ], label="Payment Method", value='Electronic check'),

        # Numeric Features
        gr.Number(label="Tenure (months)", value=1, minimum=0, maximum=100),
        gr.Number(label='Monthly Charges ($)', value=85.0, minimum=0.0, maximum=200.0),
        gr.Number(label='Total Charges ($)', value=85.0, minimum=0.0, maximum=10000.0),
    ],
    outputs=gr.Textbox(label='Churn Prediction', lines=2),
    title='Telco Customer Churn Prediction',
    description="""
    This application predicts whether a customer will churn or not based on their demographic and service information.
    """,
    examples = [
        # High Churn Risk Example
        ["Female", "No", "No", "Yes", "No", "Fiber optic", "No", "No", "No", 
         "No", "Yes", "Yes", "Month-to-month", "Yes", "Electronic check", 
         1, 85.0, 85.0],
         # Low Churn Risk Example
        ["Male", "Yes", "Yes", "Yes", "Yes", "DSL", "Yes", "Yes", "Yes", 
         "Yes", "No", "No", "Two year", "No", "Credit card (automatic)", 
         60, 45.0, 2700.0],
    ],
    theme='soft'
)

app = gr.mount_gradio_app(
    app, 
    demo, 
    path="/ui"
)
