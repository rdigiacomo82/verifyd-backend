# PR 221 validation only. No production service routes or credentials.
FROM python:3.12-slim-bookworm AS checks
WORKDIR /checks
RUN apt-get update && apt-get install -y --no-install-recommends postgresql postgresql-client redis-server util-linux && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'fastapi==0.165.1' 'opentelemetry-api==1.45.3' 'uvicorn>=0.30' 'redis>=5.2,<7' 'websockets>=15,<16' psycopg2-binary cryptography httpx python-multipart resend
COPY . .
RUN set -eux; \
    PGBIN="$(find /usr/lib/postgresql -name initdb -type f -printf '%h\n' | head -n 1)"; \
    PGDATA="$(mktemp -d)"; chown postgres:postgres "$PGDATA"; \
    runuser -u postgres -- "$PGBIN/initdb" -D "$PGDATA" -A trust --no-locale; \
    runuser -u postgres -- "$PGBIN/pg_ctl" -D "$PGDATA" -l "$PGDATA/server.log" -o "-h 127.0.0.1 -p 5432" -w start; \
    redis-server --bind 127.0.0.1 --port 6379 --save "" --appendonly no --daemonize yes; \
    trap 'redis-cli shutdown nosave; runuser -u postgres -- "$PGBIN/pg_ctl" -D "$PGDATA" -m fast -w stop; rm -rf "$PGDATA"' EXIT; \
    for mode in enabled disabled; do \
      runuser -u postgres -- "$PGBIN/createdb" -h 127.0.0.1 -p 5432 voice_load_ci; \
      env -i PATH="$PATH" HOME=/tmp PYTHONPATH=/checks VOICE_LOAD_TEST_ISOLATED=1 VOICE_RESUME_TEST_MODE="$mode" DATABASE_URL=postgresql://postgres@127.0.0.1:5432/voice_load_ci REDIS_URL=redis://127.0.0.1:6379/15 VERIFYD_DB_POOL_MAX=16 VERIFYD_DB_POOL_WAIT_SECONDS=15 VERIFYD_WEB_PUSH_ENABLED=0 python tests/voice_call_resume.py; \
      runuser -u postgres -- "$PGBIN/dropdb" -h 127.0.0.1 -p 5432 voice_load_ci; \
      redis-cli -n 15 FLUSHDB; \
    done; \
    printf '%s\n' '{"ok":true,"candidate":"97be06c70173f89124fdcc1da5b75d8984e86a40","enabled_mode":"passed","disabled_mode":"passed","production_connected":false,"native_media_tested":false}' > /checks/result.json
FROM python:3.12-slim-bookworm
WORKDIR /app
COPY --from=checks /checks/result.json /app/result.json
COPY ops/safety-session-validation/health.py /app/health.py
USER 65534
CMD ["python","/app/health.py"]
