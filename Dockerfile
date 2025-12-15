# Usamos una imagen ligera de Python
FROM python:3.10-slim

# Instalar dependencias del sistema necesarias para audio (libsndfile)
# curl es útil para healthchecks
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copiamos requerimientos e instalamos
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el código fuente
COPY diarization_api.py .

# Documentamos el puerto
EXPOSE 2021

# Comando de inicio con Gunicorn (Servidor de producción)
# Workers = 2 para manejar un par de peticiones simultáneas
# Timeout alto (300s) porque Whisper puede tardar en responder
CMD ["python", "-m", "gunicorn", "-b", "0.0.0.0:2021", "--workers", "2", "--timeout", "300", "diarization_api:app"]