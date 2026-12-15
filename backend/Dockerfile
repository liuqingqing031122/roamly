# Roamly API: FastAPI on uvicorn, one worker, served only to the frontend container.
#
# Secrets never enter the image: there are no ARG or ENV keys here, the build context
# only allows pyproject.toml, uv.lock, and src/ (see .dockerignore), and the API key
# comes from the environment at run time (compose `env_file`).

FROM python:3.12.16-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, from the lockfile only, so this layer is reused when the source
# changes. `--locked` fails the build if uv.lock does not match pyproject.toml.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Then the project itself, installed into the same environment (not editable, so the
# installed package does not depend on /app/src at run time).
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable \
    && python -c "import roamly.main"

# A non-root user. /data holds the caches and run directories (`.roamly_cache/` and
# `.roamly_runs/`, relative to the working directory); compose mounts the named volume
# `roamly-data` here, which takes this owner when it is first created.
RUN useradd --system --uid 10001 --user-group --no-create-home --home-dir /data roamly \
    && mkdir /data \
    && chown roamly:roamly /data
USER roamly
WORKDIR /data
VOLUME ["/data"]

EXPOSE 8000

# /health with Host 127.0.0.1, which the API's local-only Host check accepts.
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# 0.0.0.0 inside the container only: compose publishes no backend port to the host, so
# the API is reachable only from the frontend container. Web runs keep in-process locks
# and background threads, so there must be exactly one worker (and one replica).
CMD ["uvicorn", "roamly.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
