import time

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

MLFLOW_URI = "http://mlflow:5000"
MODEL_NAME = "iris_model"
MLFLOW_URI = "http://mlflow:5000"
mlflow.set_tracking_uri(MLFLOW_URI)


app = FastAPI()
client = MlflowClient(tracking_uri=MLFLOW_URI)

# ✅ cache global
state = {"model": None, "version": None, "last_check": 0}

REFRESH_INTERVAL = 10  # secondes


# ✅ schema
class PredictionRequest(BaseModel):
    features: list[float]


# # ✅ récupération version production
# def get_production_version():
#     latest = client.get_latest_versions(MODEL_NAME, stages=["Production"])
#     if not latest:
#         raise Exception("No model in Production stage")
#     return latest[0].version
# ✅ récupération version via ALIAS
# def get_production_version():
#     try:
#         # On demande explicitement la version liée à l'ALIAS "Production"
#         alias_info = client.get_model_version_by_alias(MODEL_NAME, "Production")
#         return alias_info.version
#     except Exception:
#         raise Exception(
#             f"L'alias 'Production' n'est pas défini pour le modèle {MODEL_NAME}"
#         )
def get_production_version():
    try:
        alias_info = client.get_model_version_by_alias(MODEL_NAME, "production")
        return alias_info.version
    except Exception as e:
        # Affiche l'erreur réelle dans les logs de ton conteneur API
        print(f"DEBUG MLFLOW: {str(e)}")
        raise Exception(f"MLflow error detail: {str(e)}")


# ✅ chargement avec cache + auto-refresh
def load_model():
    now = time.time()

    # ✅ éviter de spam MLflow
    if now - state["last_check"] < REFRESH_INTERVAL:
        return state["model"]

    try:
        prod_version = get_production_version()

        # # ✅ reload uniquement si nouvelle version
        # if state["model"] is None or prod_version != state["version"]:
        #     print(f"🔄 Loading model version {prod_version}")

        #     model_uri = f"models:/{MODEL_NAME}/Production"
        #     state["model"] = mlflow.pyfunc.load_model(model_uri)
        #     state["version"] = prod_version

        # ✅ reload uniquement si nouvelle version
        if state["model"] is None or prod_version != state["version"]:
            print(f"🔄 Loading model version {prod_version} from Alias @production")
            # Utiliser @ pour un Alias (au lieu de / pour un Stage)
            model_uri = f"models:/{MODEL_NAME}@production"
            state["model"] = mlflow.pyfunc.load_model(model_uri)
            state["version"] = prod_version

        state["last_check"] = now
        return state["model"]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MLflow error: {str(e)}")


# ✅ health check
@app.get("/")
def root():
    return {"message": "API ML Factory active"}


# ✅ predict
@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        model = load_model()

        features = list(map(float, request.features))

        if len(features) != 4:
            raise HTTPException(status_code=400, detail="Expected 4 features")

        df = pd.DataFrame([features])

        prediction = model.predict(df)[0]

        return {"prediction": int(prediction), "model_version": state["version"]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
