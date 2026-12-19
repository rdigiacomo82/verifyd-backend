"""Container bootstrap. Startup and refresh failures never label files clean."""
import os
import subprocess
import threading
import time

import uvicorn


def refresh():
    try:
        result = subprocess.run(
            ["/usr/bin/freshclam", "--stdout"], timeout=300, check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def refresh_loop():
    while True:
        time.sleep(6 * 60 * 60)
        refresh()


if __name__ == "__main__":
    if not refresh():
        # Never start a new scanner with missing or unverified signatures.
        raise SystemExit("Initial ClamAV database refresh failed.")
    threading.Thread(target=refresh_loop, daemon=True).start()
    uvicorn.run("upload_scanner.service:app", host="0.0.0.0",
                port=int(os.getenv("PORT", "10000")), workers=1,
                limit_concurrency=4, timeout_keep_alive=5, access_log=False)
