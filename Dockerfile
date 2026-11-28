# ResearchPilot: FastAPI backend + Streamlit UI in one container.
# The backend listens on 127.0.0.1:8000 inside the container only; Streamlit is the
# public entry point on $PORT (Render sets PORT, default 10000).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, for layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .

# Runtime data (SQLite, checkpoints, ChromaDB, uploads, reports) lives under /app/data,
# which is where the persistent disk is mounted.
ENV REPORTS_DIR=data/reports \
    API_HOST=127.0.0.1 \
    API_PORT=8000 \
    BACKEND_URL=http://127.0.0.1:8000 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true

EXPOSE 10000

CMD ["sh", "-c", "python run.py all --port ${PORT:-10000}"]
