FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY English_tuition_org_v3.py .

ENV PORT=8011
EXPOSE 8011

CMD ["sh", "-c", "uvicorn English_tuition_org_v3:app --host 0.0.0.0 --port ${PORT}"]
