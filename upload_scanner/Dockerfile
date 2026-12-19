# Standalone service only. Never build this as the production API image.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends clamav clamav-freshclam ca-certificates libseccomp2 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app /var/lib/clamav /var/log/clamav \
    && chown -R clamav:clamav /var/lib/clamav /var/log/clamav
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.165.1 uvicorn==0.52.1
COPY upload_scanner /app/upload_scanner
USER clamav
# Refresh signatures before scanning; stale or missing signatures fail closed.
# Periodic refresh is independent of the API and runs with no app credentials.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "upload_scanner.start"]

