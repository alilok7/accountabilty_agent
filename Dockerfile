# Accountability Agent — container image for 24/7 hosting.
# All state lives in Supabase (Postgres + pgvector), so the container is
# stateless and host-portable. Set env vars on the host (never bake secrets in).
FROM python:3.11-slim

WORKDIR /app

# Install deps first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code.
COPY accountability_agent ./accountability_agent

# Long-polling worker (no inbound port needed).
CMD ["python", "-m", "accountability_agent"]
