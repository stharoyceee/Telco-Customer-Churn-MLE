"""
Runs sequentially load -> validate -> preprocess -> feature engineering
"""

import os
import sys
import time
import argparse
import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, precision_score, recall_score, 
    f1_score, roc_auc_score
)
from xgboost import XGBClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.utils.validate_data import validate_telco_data


def main(args):

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlruns_path = args.mlflow_uri or f"file://{project_root}/mlruns"
    mlflow.set_tracking_uri(mlruns_path)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run():

        mlflow.log_param("model", "xgboost")
        mlflow.log_param("threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)

        # Load
        print("Loading Data")
        df = load_data(args.input)
        print(f"Data loaded with shape: {df.shape}")

        # Validation
        print("Validating Data")
        is_valid , failures = validate_telco_data(df)
        mlflow.log_metric("data_validation_passed", int(is_valid))

        if not is_valid:
            import json
            mlflow.log_text(json.dumps(failures, indent=2), artifact_file="failed_expectations.json")
            raise ValueError(f"Data validation failed with {len(failures)} failures. See mlflow run artifacts for details.")
        else:
            print(f"Data validation passed with {len(failures)} failures.")

        # Preprocess
        print("Preprocessing Data")
        df = preprocess_data(df)

        processed_path = os.path.join(project_root, "data", "processed", "processed_data.csv")
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df.to_csv(processed_path, index=False)
        print(f"Processed data saved to {processed_path}, shape: {df.shape}")

        # Feature Engineering
        print("Building Features")
        targets = args.target
        if targets not in df.columns:
            raise ValueError(f"Target column '{targets}' not found in dataframe columns: {df.columns.tolist()}")
        
        df_enc = build_features(df, target_col=targets)

        for c in df_enc.select_dtypes(include=['bool']).columns:
            df_enc[c] = df_enc[c].astype(int)
        
        print(f"Features built, shape: {df_enc.shape}")

        # Saving Metadata for serving consisntency
        import json
        import joblib

        artifcats_dir = os.path.join(project_root, "artifacts")
        os.makedirs(artifcats_dir, exist_ok=True)

        feature_cols = list(df_enc.drop(columns=[targets]).columns)

        with open(os.path.join(artifcats_dir, "feature_cols.json"), "w") as f:
            json.dump(feature_cols, f)

        with open(os.path.join(artifcats_dir, "feature_cols.txt"), "w") as f:
            f.write("\n".join(feature_cols))
        
        mlflow.log_text("\n".join(feature_cols), artifact_file="feature_cols.txt")

        preprocessing_artifacts = {
            "feature_cols": feature_cols,
            "target_col": targets
        }
        joblib.dump(preprocessing_artifacts, os.path.join(artifcats_dir, "preprocessing_artifacts.pkl"))
        mlflow.log_artifact(os.path.join(artifcats_dir, "preprocessing_artifacts.pkl"))
        print(f"Saved {len(feature_cols)} feature columns and preprocessing artifacts to {artifcats_dir}")

        # Splitting dataset into train and test

        X = df_enc.drop(columns=[targets])
        y = df_enc[targets]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=args.test_size, 
            stratify= y,
            random_state=42
        )

        print(f"Train/Test split done. Train shape: {X_train.shape}, Test shape: {X_test.shape}")


        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        print(f"Class imbalance ratio: {scale_pos_weight:.3f}")

        # Training Model
        print("Training XGBoost model with scale_pos_weight")

        model = XGBClassifier(
            n_estimators=301,
            learning_rate=0.034,
            max_depth=7,

            subsample=0.95,
            colsample_bytree=0.98,

            random_state=42,
            n_jobs=-1,
            eval_metric='logloss',

            scale_pos_weight=scale_pos_weight
        )

        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        print(f"Model trained in {train_time:.2f} seconds.")
        mlflow.log_metric("train_time", train_time)

        # Evaluate Model
        print("Evaluating Model")

        t1 = time.time()
        proba = model.predict_proba(X_test)[:, 1]

        y_pred = (proba >= args.threshold).astype(int)
        pred_time = time.time() - t1
        mlflow.log_metric("prediction_time", pred_time)

        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, proba)

        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        print(f"Model Performance:")
        print(f"Precision: {prec:.4f}, Recall: {rec:.4f}, F1 Score: {f1:.4f}, ROC AUC: {roc_auc:.4f}")


        # Saving Model
        print("Saving Model in MLflow")

        mlflow.xgboost.log_model(model, name="XGBoost")

        # Final Summary
        print('Grand Summary: ')
        print(f"Train Time: {train_time:.2f} seconds, Prediction Time: {pred_time:.2f} seconds")
        print(f"Samples per second: {X_test.shape[0] / pred_time:.0f}")

        print(f"\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, digits=3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run the ML pipeline for Telco Churn Prediction")
    p.add_argument("--input", type=str, required=True, help="Path to the input CSV file")
    p.add_argument("--target", type=str, required=True, default='Churn')
    p.add_argument("--test_size", type=float, default=0.2, help="Test size for train/test split")
    p.add_argument("--threshold", type=float, default=0.35, help="Threshold for classification")
    p.add_argument("--experiment_name", type=str, default="Telco_Churn_Prediction", help="MLflow experiment name")
    p.add_argument("--mlflow_uri", type=str, default=None, help="MLflow tracking URI")

    args = p.parse_args()

    main(args)

"""
To run the code in the venv:
uv run scripts/run_pipeline.py \
--input data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
--target Churn

To save the model for serving:

mkdir -p src/serving/model

MODEL_PATH="mlruns/795632974848060980/models/m-fec5e184b68548beb861a622338d07c2"
RUN_ID=$(grep "source_run_id:" "$MODEL_PATH/meta.yaml" | awk '{print $2}')



rm -rf src/serving/model/*
cp -r "$MODEL_PATH/artifacts/"* src/serving/model/
cp "mlruns/795632974848060980/$RUN_ID/artifacts/feature_cols.txt" src/serving/model/
cp artifacts/feature_cols.json src/serving/model/
"""