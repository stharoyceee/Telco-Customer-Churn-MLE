import mlflow
import pandas as pd
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

def train_model(df: pd.DataFrame, target_col: str):

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )

    with mlflow.start_run():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)

        mlflow.log_param("n_estimators", 300)
        mlflow.log_param("learning_rate", 0.1)
        mlflow.log_param("max_depth", 6)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("recall", recall)

        mlflow.xgboost.log_model(model, "model")

        train_ds = mlflow.data.from_pandas(df, source = 'training_data')
        mlflow.log_input(train_ds, context="training")

        print(f'Model trained with Accuracy: {accuracy} and Recall: {recall}')

