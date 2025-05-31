FROM python:3.10-slim


WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip
RUN pip install -r requirements.txt

COPY main.py .
COPY .env_secret_file .env
COPY mlflow-access.json /tmp/mlflow-access.json
# COPY .env .

# Expose the port
EXPOSE 8080


# Run the application with Uvicorn on 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]




