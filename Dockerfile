FROM python:3.12-slim

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Data (documents.jsonl, indexes, monitoring.db) is expected to be built by
# running ingestion/ingest.py and search/search.py, or mounted as a volume --
# see docker-compose.yml.

EXPOSE 8501 8502

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
