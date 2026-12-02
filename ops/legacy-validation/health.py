"""Read-only validation status; no real application routes or credentials."""
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

RESULT = Path("/app/result.json").read_bytes()

class Status(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/health"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(RESULT)))
        self.end_headers()
        self.wfile.write(RESULT)

HTTPServer(("0.0.0.0", int(os.environ.get("PORT", "10000"))), Status).serve_forever()
