import os

import boto3
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris

# 1. On change l'import pour le nouveau modèle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# configuration MinIO
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ["AWS_ACCESS_KEY_ID"] = "minioadmin"
os.environ["AWS_SECRET_ACCESS_KEY"] = "minioadmin"


def prepare_minio():
    """Créer le bucket mlflow si il n'existe pas"""
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    )
    buckets = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    if "mlflow" not in buckets:
        s3.create_bucket(Bucket="mlflow")
        print("Bucket mlflow créé")


def train_and_register():
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("iris_experiment")

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    # 2. Nouveau modèle : RandomForest au lieu de LogisticRegression
    model = RandomForestClassifier(n_estimators=100, random_state=42)

    with mlflow.start_run():
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_metric("accuracy", accuracy)

        model_name = "iris_model"

        # On enregistre le modèle (cela créera la Version 2 dans MLflow)
        mlflow.sklearn.log_model(
            sk_model=model, artifact_path="model", registered_model_name=model_name
        )

    # 3. PHASE 2 : ON NE FORCE PLUS L'ALIAS AUTOMATIQUEMENT
    # On commente les lignes ci-dessous pour simuler un choix manuel

    # client = MlflowClient()
    # latest_version = client.get_latest_versions(model_name, stages=["None"])[0].version
    # client.set_registered_model_alias(model_name, "Production", latest_version)

    print("✅ Modèle Version 2 (RandomForest) enregistré dans MLflow.")
    print("⚠️  L'alias 'Production' n'a PAS été mis à jour automatiquement (Phase 2).")


if __name__ == "__main__":
    prepare_minio()
    train_and_register()
