import os

import boto3
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Charge la configuration globale pour synchroniser le script avec le reste du projet
load_dotenv()

# --- CONFIGURATION TECHNIQUE (ACCÈS AU "HANGAR" DEPUIS TON PC) ---

# Définit l'adresse locale du stockage car le script tourne hors Docker
S3_ENDPOINT = "http://localhost:9000"
# Définit l'adresse locale du serveur de suivi car le script tourne hors Docker
TRACKING_URI = "http://localhost:5000"

# Injecte les clés de sécurité dans l'environnement pour que MLflow puisse discuter avec MinIO
os.environ["MLFLOW_S3_ENDPOINT_URL"] = S3_ENDPOINT
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")

# --- CONFIGURATION MÉTIER (RÉCUPÉRÉE DEPUIS LE .ENV) ---

# Récupère le nom officiel du modèle pour éviter de créer un doublon par erreur de saisie
MODEL_NAME = os.getenv("MODEL_NAME", "iris_model")
# Récupère le nom de l'alias validé (ex: "production") pour savoir quelle étiquette coller au modèle
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")


def prepare_minio():
    """Garantit l'existence de l'infrastructure de stockage avant l'entraînement"""

    # Prépare la connexion au service de stockage de fichiers
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    )

    # Liste les espaces existants pour vérifier si l'installation initiale est faite
    buckets = [b["Name"] for b in s3.list_buckets()["Buckets"]]

    # Crée l'espace racine si c'est la toute première exécution du projet
    if "mlflow" not in buckets:
        s3.create_bucket(Bucket="mlflow")
        print("✅ Bucket 'mlflow' créé avec succès.")


def train_and_register():
    """Gère le cycle de vie complet : Apprentissage -> Archivage -> Étiquetage"""

    # Connecte le script au cerveau central de MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    # Regroupe les essais sous un nom d'expérience cohérent pour l'analyse
    mlflow.set_experiment("iris_experiment")

    # Charge les données brutes qui vont servir de base à la connaissance
    iris = load_iris()

    # Isole une partie des données pour tester la fiabilité réelle du modèle final
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    # Initialise l'algorithme de classification (le cerveau du modèle)
    model = LogisticRegression(max_iter=200)

    # Démarre l'enregistrement chronologique de cette tentative d'entraînement
    with mlflow.start_run():
        # Lance la phase d'apprentissage automatique sur les données d'entraînement
        model.fit(X_train, y_train)

        # Mesure la précision pour décider si le modèle mérite d'aller en production
        accuracy = model.score(X_test, y_test)

        # Note les réglages utilisés pour pouvoir reproduire ce résultat plus tard
        mlflow.log_param("model_type", "LogisticRegression")
        # Enregistre le score de réussite pour comparer cette version aux précédentes
        mlflow.log_metric("accuracy", accuracy)

        # Sauvegarde le modèle mathématique dans le catalogue central
        mlflow.sklearn.log_model(
            sk_model=model, artifact_path="model", registered_model_name=MODEL_NAME
        )

    # Ouvre l'interface de gestion du catalogue des modèles
    client = MlflowClient()

    # Identifie le numéro de version unique que MLflow vient de générer
    latest_version = client.get_latest_versions(MODEL_NAME, stages=["None"])[0].version

    # Applique l'étiquette (alias) cible pour que l'API sache que c'est la version à utiliser
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, latest_version)

    print(f"🚀 Modèle '{MODEL_NAME}' version {latest_version} mis en '{MODEL_ALIAS}'")


if __name__ == "__main__":
    prepare_minio()
    train_and_register()
