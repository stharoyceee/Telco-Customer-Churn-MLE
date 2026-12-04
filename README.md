# Telco Customer Churn — End-to-End Machine Learning Engineering Pipeline

An end-to-end, production-ready Machine Learning Engineering (MLE) system that predicts customer churn for a telecommunications provider. The project covers automated data validation, feature engineering, Optuna hyperparameter tuning, MLflow experiment tracking, dual FastAPI + Gradio serving, Docker containerization, and automated CI/CD deployment to Docker Hub via GitHub Actions.

---

## Architecture Overview

```text
Raw Dataset (CSV)
   │
   ▼
[1. Data Validation] ──► Great Expectations schema & quality checks
   │
   ▼
[2. Preprocessing & Feature Engineering] ──► Binary mapping, numeric casting, one-hot encoding
   │
   ▼
[3. Training & Tuning] ──► Optuna hyperparameter search + XGBoost classifier
   │
   ▼
[4. Experiment Tracking] ──► MLflow metrics, model artifacts (.ubj), & feature schemas
   │
   ▼
[5. Model Serving] ──► FastAPI REST API (/predict, /docs) + Gradio Web UI (/ui)
   │
   ▼
[6. Containerization & CI/CD] ──► Docker image built & pushed via GitHub Actions to Docker Hub
