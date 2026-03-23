import pandas as pd
import requests
import streamlit as st

API_URL = "http://api:8000/predict"

st.set_page_config(page_title="ML Factory", layout="centered")

st.title("🌸 ML Factory - Iris Predictor")

# Charger dataset
try:
    df = pd.read_csv("/app/data/iris_test.csv")
except Exception:
    st.error("❌ Dataset introuvable. Vérifie iris_test.csv")
    st.stop()

# Affichage dataset
st.subheader("📊 Dataset de test")
st.dataframe(df)

# Sélection
index = st.slider("Choisir une ligne", 0, len(df) - 1, 0)

features = df.drop(columns=["target"])
row = features.iloc[index].tolist()

st.write("### 🔍 Données sélectionnées")
st.write(row)

# Bouton prédiction
if st.button("🔮 Prédire"):
    try:
        response = requests.post(API_URL, json={"features": row})

        if response.status_code == 200:
            result = response.json()

            # ✅ Badge version modèle
            st.markdown(
                f"""
                <div style="padding:10px;border-radius:10px;background-color:#222;color:white">
                🧠 <b>Modèle en production :</b> Version {result["model_version"]}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ✅ Mapping classes
            classes = ["setosa", "versicolor", "virginica"]

            pred = result["prediction"]
            proba = result.get("probabilities", [])

            # ✅ Sécurité si pas de proba
            if len(proba) == 0:
                st.success(f"🌼 Classe prédite : {classes[pred]}")
                st.warning("⚠️ Probabilités non disponibles")
                st.stop()

            confidence = proba[pred]

            # ✅ Affichage prédiction + confiance
            st.success(f"🌼 Classe prédite : {classes[pred]} ({confidence * 100:.1f}%)")

            # ✅ Barre de confiance
            st.progress(int(confidence * 100))

            # ✅ Alerte si modèle incertain
            if confidence < 0.6:
                st.warning("⚠️ Modèle peu sûr de cette prédiction")

            # ✅ Graphique propre
            st.subheader("📈 Probabilités par classe")

            df_proba = pd.DataFrame({"classe": classes, "probabilité": proba})

            st.bar_chart(df_proba.set_index("classe"))

        else:
            st.error(f"Erreur API: {response.text}")

    except Exception as e:
        st.error(f"❌ Impossible de contacter l'API: {e}")
