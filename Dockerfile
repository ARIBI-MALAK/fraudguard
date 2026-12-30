# Une seule image pour l'API et l'interface : docker-compose.yml choisit la commande.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Les dépendances d'abord : elles ne sont pas réinstallées quand seul le code change.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY .streamlit ./.streamlit
COPY api ./api
COPY app ./app
COPY database ./database
COPY src ./src
COPY scripts ./scripts
COPY docs/index.html ./docs/index.html

# Les modèles et les données ne sont pas copiés : ils sont montés par docker-compose.yml.
EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
