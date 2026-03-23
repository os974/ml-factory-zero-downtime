# 🏭 ML Factory: Zero-Downtime ML Infrastructure

Ce projet implémente une infrastructure MLOps complète visant à découpler l'entraînement des modèles de leur mise en production. Grâce à l'utilisation d'un **Model Registry** et d'un **Object Storage**, l'intelligence de l'application est mise à jour dynamiquement sans aucun redémarrage de conteneur.

## 🚀 Vision Technologique

L'architecture repose sur trois piliers :
1. **Isolation Totale** : Chaque composant (API, Front, MLflow, MinIO) possède son propre environnement.
2. **Zero-Downtime** : L'API FastAPI interroge MLflow toutes les 10 secondes pour vérifier si l'alias `@production` a été déplacé vers une nouvelle version.
3. **Performance** : Utilisation de `uv` pour une gestion des dépendances et des builds Docker ultra-rapides.

## 🏗️ Architecture du Projet

```text
ml-factory-project/
├── src/
│   ├── api/          # FastAPI : Service d'inférence avec cache & hot-reload
│   ├── front/        # Streamlit : Interface utilisateur et monitoring de version
│   └── train/        # Scripts d'entraînement (Local -> MLflow)
├── docker-compose.yml # Orchestration de l'infrastructure
├── pyproject.toml     # Gestion centralisée via UV
└── .env               # Configuration (S3, MLflow, Secrets)
```

## 🛠️ Installation Rapide

### 1. Préparer l'infrastructure
Assurez-vous d'avoir Docker et `uv` installés, puis lancez les services :
```bash
# Lancement de MinIO, MLflow, l'API et le Front
docker compose up -d
```

### 2. Accès aux interfaces
| Service | URL | Description |
| :--- | :--- | :--- |
| **Streamlit** | `http://localhost:8501` | Interface de test |
| **MLflow UI** | `http://localhost:5000` | Registre des modèles |
| **MinIO UI** | `http://localhost:9001` | Stockage S3 des artefacts |
| **FastAPI** | `http://localhost:8000` | Documentation de l'API |

---

## 🧪 Scénario de Validation (Phase 2)

Le projet démontre la transition fluide entre deux modèles :

### Étape 1 : Entraînement initial
Lancez le premier script d'entraînement (ex: Logistic Regression). Le modèle est envoyé vers MLflow et marqué automatiquement comme `production`. L'application Streamlit affiche instantanément **Version 1**.

### Étape 2 : Le Choix du Chef (Manuel)
1. Exécutez le script `trainclass.py` (Random Forest).
2. Le modèle est enregistré en **Version 2** dans MLflow, mais l'alias `production` reste sur la V1.
3. **Action Manuelle** : Allez sur `localhost:5000`, sélectionnez la Version 2 et attribuez-lui l'alias `production`.
4. **Constat** : L'API détecte le changement sous 10s. Streamlit bascule sur le nouveau modèle sans aucune interruption de service.

## ⚙️ Détails Techniques

- **Hot-Reloading** : L'API implémente un système de cache avec un `REFRESH_INTERVAL` pour éviter de surcharger le serveur MLflow tout en restant réactive.
- **Stockage Persistant** : Tous les modèles sont stockés dans un bucket S3 géré par MinIO, garantissant la persistance même après un crash.
- **Sensibilité à la casse** : Notez que l'alias utilisé dans ce projet est `production` (minuscules).

---
*Projet réalisé dans le cadre du module MLOps - Infrastructure Factory.*
