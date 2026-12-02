# Disposable PR #181 integration gate. No production services or credentials.
FROM python:3.11-slim-bookworm AS checks
WORKDIR /checks
RUN apt-get update && apt-get install -y --no-install-recommends postgresql postgresql-client util-linux && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir "fastapi>=0.100,<1" "httpx>=0.27,<1" "psycopg2-binary>=2.9,<3" "twilio>=9,<10" "python-multipart>=0.0.9"
COPY requirements.txt ./
# Skip only heavyweight inference-model libraries; no AI/video analysis is exercised.
RUN grep -vE '^(torch|torchvision|transformers|mediapipe)>' requirements.txt > /tmp/api-smoke-requirements.txt && python -m pip install --no-cache-dir -r /tmp/api-smoke-requirements.txt
COPY . .
COPY tests/test_legacy_security_hardening.py tests/test_legacy_security_integration.py ./tests/
RUN set -eux; \
    PGBIN="$(find /usr/lib/postgresql -name initdb -type f -printf '%h\n' | head -n 1)"; \
    PGDATA="$(mktemp -d)"; chown postgres:postgres "$PGDATA"; \
    runuser -u postgres -- "$PGBIN/initdb" -D "$PGDATA" -A trust --no-locale; \
    runuser -u postgres -- "$PGBIN/pg_ctl" -D "$PGDATA" -l "$PGDATA/server.log" -o "-h 127.0.0.1 -p 5432" -w start; \
    trap 'runuser -u postgres -- "$PGBIN/pg_ctl" -D "$PGDATA" -m fast -w stop; rm -rf "$PGDATA"' EXIT; \
    runuser -u postgres -- "$PGBIN/createdb" -h 127.0.0.1 -p 5432 verifyd_legacy_ci; \
    export DATABASE_URL=postgresql://postgres@127.0.0.1:5432/verifyd_legacy_ci VERIFYD_DB_POOL_MAX=4; \
    python -m py_compile main.py database.py trust_desk.py trust_message.py legacy_security.py; \
    python -m unittest discover -s tests -p test_legacy_security_hardening.py -v; \
    python -m unittest discover -s tests -p test_legacy_security_integration.py -v; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" REDIS_URL=redis://127.0.0.1:6379/0 ADMIN_KEY=synthetic-ci-admin DATA_ROOT=/tmp/verifyd-ci VERIFYD_SAFETY_MAIL_QUEUE_WORKER_ENABLED=0 VERIFYD_SAFETY_INCIDENT_DELIVERY_WORKER_ENABLED=0 VERIFYD_SAFETY_PRINCIPAL_ALERTS_ENABLED=0 VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED=0 VERIFYD_CIRCLE_FCM_PREFLIGHT_ON_STARTUP=0 PYTHONPATH=/checks python ops/legacy-validation/full_app_smoke.py; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks VERIFYD_SAFETY_STUDENT_REGISTRATION_INVITES_ENABLED=0 python -m unittest discover -s tests -p 'test_school_student_email.py' -v; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks VERIFYD_SAFETY_STUDENT_REGISTRATION_INVITES_ENABLED=0 python -m unittest discover -s tests -p 'test_school_student_device.py' -v; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks VERIFYD_SAFETY_TRAINING_ENABLED=1 VERIFYD_SAFETY_STUDENT_DEVICE_ENABLED=1 VERIFYD_SAFETY_STUDENT_DEVICE_SCHOOL_IDS=synthetic-school VERIFYD_SAFETY_STUDENT_EMAIL_ENABLED=1 VERIFYD_SAFETY_STUDENT_EMAIL_SCHOOL_IDS=synthetic-school VERIFYD_SAFETY_STUDENT_REGISTRATION_INVITES_ENABLED=0 python ops/legacy-validation/student_invite_smoke.py; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python -m unittest -v test_safety_optional_guardian_review_note; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python ops/initial_school_notice_smoke.py; \
    env -i PATH="$PATH" HOME=/tmp DATABASE_URL="$DATABASE_URL" PYTHONPATH=/checks python ops/student_closure_smoke.py; \
    printf '%s\n' '{"ok":true,"candidate":"eb475e6dfb680a91497d0d267f5f6eb6f12c28de","scope":"isolated synthetic PostgreSQL, ZIP, Twilio and API startup/admin/OTP smoke tests","student_candidate":"7b13902ba577ba8c7f1a7a007164e3d2b68ea61e","student_invite_checks":true,"production_connected":false}' > /checks/result.json
FROM python:3.11-slim-bookworm
WORKDIR /app
COPY --from=checks /checks/result.json /app/result.json
COPY ops/legacy-validation/health.py /app/health.py
USER 65534
CMD ["python","/app/health.py"]
