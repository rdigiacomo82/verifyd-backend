# Standalone security scanner image. Never build as the primary API image.
FROM clamav/clamav-debian:1.5.5@sha256:cae7b04f62d66416f2355847b4b300df1d6c18244a15cc6ec1733665eafac9a4
USER root
# Use the vendor's patched engine; avoid the lagging distro engine package.
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates libseccomp2 openssl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app /var/lib/clamav /var/log/clamav /etc/clamav \
    && chown -R clamav:clamav /var/lib/clamav /var/log/clamav \
    && for bin in clamscan freshclam; do p="$(command -v "$bin")"; test -n "$p"; if [ "$p" != "/usr/bin/$bin" ] && [ ! -e "/usr/bin/$bin" ]; then ln -s "$p" "/usr/bin/$bin"; fi; test -x "/usr/bin/$bin"; done \
    && /usr/bin/clamscan --version | grep -E '^ClamAV 1[.]4[.]7(/|$)' \
    && printf '%s\n' 'DatabaseDirectory /var/lib/clamav' 'DatabaseOwner clamav' 'DatabaseMirror database.clamav.net' > /etc/clamav/freshclam.conf \
    && python3 -m venv /opt/verifyd-venv \
    && /opt/verifyd-venv/bin/pip install --no-cache-dir fastapi==0.165.1 uvicorn==0.52.1
ENV PATH="/opt/verifyd-venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY upload_scanner /app/upload_scanner
USER clamav
# Do not use the inherited clamd daemon or health check.
ENTRYPOINT []
HEALTHCHECK NONE
CMD ["python", "-m", "upload_scanner.start"]
