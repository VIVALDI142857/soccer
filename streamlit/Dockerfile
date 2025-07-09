FROM python:3.10-slim


WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip
RUN pip install -r requirements.txt
RUN apt-get update && apt-get install -y curl


COPY st_ui.py .

# Expose the port
EXPOSE 8501
ENV GRADIO_SERVER_NAME="0.0.0.0"

CMD ["streamlit", "run", "st_ui.py"]