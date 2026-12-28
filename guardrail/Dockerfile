# Self-healing ML guardrail image.
# Build context = project root (see docker-compose.yml), so scripts/ and models/ are copied in.
FROM docker:27-cli AS dockercli

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is required by LightGBM; the docker CLI lets the guardrail inspect/restart sibling containers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker

WORKDIR /app

COPY guardrail/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY scripts/ /app/scripts/
COPY models/ /app/models/
COPY models_win/ /app/models_win/
COPY guardrail/entrypoint.sh /app/entrypoint.sh
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh && mkdir -p /app/logs

ENTRYPOINT ["/app/entrypoint.sh"]
