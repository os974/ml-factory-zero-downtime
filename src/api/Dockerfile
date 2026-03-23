FROM python:3.11-slim

# Install uv depuis l'image officielle
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copier les fichiers de dépendances en premier pour le cache Docker
COPY pyproject.toml uv.lock ./

# Installer les dépendances sans créer de venv (plus simple en Docker)
RUN uv pip install --system --no-cache -r pyproject.toml

# On copie TOUT le projet (pour avoir accès à src/api)
COPY . .

EXPOSE 8000

# On lance Uvicorn en pointant vers le bon chemin de module : src.api.main:app
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
