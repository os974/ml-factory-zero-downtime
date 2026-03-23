# Utilisation d'une image légère
FROM python:3.11-slim

# Installation de 'uv' depuis l'image officielle
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copie des fichiers de configuration de dépendances (pyproject.toml et uv.lock)
COPY pyproject.toml uv.lock* ./

# Installation des dépendances via uv (mode système pour Docker)
RUN uv pip install --system --no-cache -r pyproject.toml

# Copie du code source du front et des données
COPY src/front /app
COPY data /app/data

# Exposition du port Streamlit
EXPOSE 8501

# Lancement de l'application Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]