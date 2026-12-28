# The API. `docker compose up` runs it behind the frontend's nginx (frontend/Dockerfile).
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /srv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 PYTHONUNBUFFERED=1

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations
COPY config ./config
RUN uv sync --locked

ENV PATH="/srv/.venv/bin:$PATH"
RUN useradd --system --uid 10001 harness
USER harness
EXPOSE 8000

# Migrations, then the API. Only nginx reaches this port (it isn't published), so
# trusting its X-Forwarded-For is safe; nginx overwrites the header with the
# client's address, which the login limits then see.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn harness.api.app:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips='*'"]
