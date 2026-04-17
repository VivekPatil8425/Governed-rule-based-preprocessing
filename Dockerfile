# Governed preprocessing UI — Streamlit
# Build:  docker build -t autops-app .
# Run:    docker run -p 8501:8501 autops-app

FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

# .streamlit/config.toml sets defaults; PORT is set by some hosts (e.g. Railway, Render).
CMD ["/bin/sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
