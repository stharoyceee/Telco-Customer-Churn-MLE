import os
import pandas as pd
import mlflow

MODEL_DIR = "src/serving/model"

try: 
    model = mlflow.xgboost.load_model(MODEL_DIR)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    
    try:
        import glob
        local_model_paths = glob.glob("./mlruns/*/models/*/artifacts/MLmodel")
        if local_model_paths:
            latest_model = max(local_model_paths, key=os.path.getmtime)
            MODEL_DIR = os.path.dirname(latest_model)
            model = mlflow.xgboost.load_model(MODEL_DIR)
            print("Model loaded successfully from local path.")
        else:
            raise Exception("No model found in local mlruns directory.")
    except Exception as fallback_error:
        raise Exception(f"Failed to load model from both /app/model and local mlruns directory: {fallback_error}")

try:
    feature_file = os.path.join(MODEL_DIR, "feature_cols.txt")
    with open(feature_file) as f:
        FEATURE_COLS = [ln.strip() for ln in f if ln.strip()]
    print(f"Feature columns loaded successfully: {FEATURE_COLS}")
except Exception as e:
    raise Exception(f"Error loading feature columns from {feature_file}: {e}")


BINARY_MAP = {
    "gender": {'Female': 0, 'Male': 1},
    "Partner": {"No": 0, "Yes": 1},               
    "Dependents": {"No": 0, "Yes": 1},             
    "PhoneService": {"No": 0, "Yes": 1},          
    "PaperlessBilling": {"No": 0, "Yes": 1}
}

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df.columns = df.columns.str.strip()

    for c in NUMERIC_COLS:
        if c in df.columns:

            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = df[c].fillna(0)

    for c, mapping in BINARY_MAP.items():
        if c in df.columns:
            df[c] = (
                df[c]
                .astype(str)
                .str.strip()
                .map(mapping)
                .astype("Int64")
                .fillna(0)
                .astype(int)
            )
    
    obj_cols = list(df.select_dtypes(include=["object", "string"]).columns)
    if obj_cols:

        df = pd.get_dummies(df, columns=obj_cols, drop_first=True)

    bool_cols = df.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)


    df = df.reindex(columns=FEATURE_COLS, fill_value=0)

    return df

def predict(input_data: dict) -> str:

    df = pd.DataFrame([input_data])

    df_enc = _serve_transform(df)

    try: 
        preds = model.predict(df_enc)

        if hasattr(preds, "tolist"):
            preds = preds.tolist()
        
        if isinstance(preds, (list, tuple)) and len(preds) == 1:
            result = preds[0]
        else:
            result = preds
    except Exception as e:
        raise Exception(f"Error during prediction: {e}")
    
    if result == 1:
        return "Likely to Churn"
    else:
        return "Not likely to Churn"