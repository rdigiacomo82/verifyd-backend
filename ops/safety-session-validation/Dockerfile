# Safety session regression gate. No production services or credentials.
FROM python:3.11-slim-bookworm AS checks
WORKDIR /checks
RUN apt-get update && apt-get install -y --no-install-recommends postgresql postgresql-client util-linux && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir "fastapi==0.165.1" "opentelemetry-api==1.45.3" "httpx>=0.27,<1" "psycopg2-binary>=2.9,<3" "twilio>=9,<10" "python-multipart>=0.0.9"
COPY requirements.txt ./
# Skip only heavyweight inference-model libraries; no AI/video analysis is exercised.
RUN grep -vE '^(torch|torchvision|transformers|mediapipe)>' requirements.txt > /tmp/api-smoke-requirements.txt && python -m pip install --no-cache-dir -r /tmp/api-smoke-requirements.txt
COPY . .
RUN set -eux; \
    PGBIN="$(find /usr/lib/postgresql -name initdb -type f -printf '%h\n' | head -n 1)"; \
    PGDATA="$(mktemp -d)"; chown postgres:postgres "$PGDATA"; \
    runuser -u postgres -- "$PGBIN/initdb" -D "$PGDATA" -A trust --no-locale; \
    runuser -u postgres -- "$PGBIN/pg_ctl" -D "$PGDATA" -l "$PGDATA/server.log" -o "-h 127.0.0.1 -p 5432" -w start; \
    trap 'runuser -u postgres -- "$PGBIN/pg_ctl" -D "$PGDATA" -m fast -w stop; rm -rf "$PGDATA"' EXIT; \
    runuser -u postgres -- "$PGBIN/createdb" -h 127.0.0.1 -p 5432 verifyd_legacy_ci; \
    export DATABASE_URL=postgresql://postgres@127.0.0.1:5432/verifyd_legacy_ci VERIFYD_DB_POOL_MAX=4; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks VERIFYD_SAFETY_STUDENT_REGISTRATION_INVITES_ENABLED=0 python -m unittest discover -s tests -p 'test_school_student_email.py' -v; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks VERIFYD_SAFETY_STUDENT_REGISTRATION_INVITES_ENABLED=0 python -m unittest discover -s tests -p 'test_school_student_device.py' -v; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python ops/student_closure_smoke.py; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python -m unittest discover -s tests -p test_school_trusted_sessions.py -v; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python ops/safety_trusted_session_smoke.py; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python ops/safety_student_otp_smoke.py; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python ops/safety_response_team_smoke.py; \
    printf '%s\n' '{"ok":true,"scope":"Safety student and adult session continuity plus closure regressions on disposable PostgreSQL","production_connected":false}' > /checks/result.json
FROM python:3.11-slim-bookworm
WORKDIR /app
COPY --from=checks /checks/result.json /app/result.json
COPY ops/safety-session-validation/health.py /app/health.py
USER 65534
CMD ["python","/app/health.py"]
