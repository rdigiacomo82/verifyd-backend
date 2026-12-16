"""Circle peer-to-peer media only: short-lived Cloudflare TURN credentials."""
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict

import requests

log = logging.getLogger("verifyd.trust_voice.circle_turn")
TTL = 4 * 60 * 60
_cache = OrderedDict()
_lock = threading.Lock()
_MAX = 1024


def _request_servers():
    key = os.environ.get("VERIFYD_CIRCLE_TURN_KEY_ID", "").strip()
    secret = os.environ.get("VERIFYD_CIRCLE_TURN_SECRET", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key) or not secret:
        return None
    # Use the installed HTTPS client verified against Realtime from production.
    # Never follow redirects with the long-lived provider bearer token.
    try:
        with requests.post(
            f"https://rtc.live.cloudflare.com/v1/turn/keys/{key}/credentials/generate-ice-servers",
            json={"ttl": TTL},
            headers={"Authorization": f"Bearer {secret}"},
            timeout=4,
            allow_redirects=False,
            stream=True,
        ) as response:
            if not 200 <= response.status_code < 300:
                log.warning("circle_turn_provider_failed status=%s", response.status_code)
                return None
            body = bytearray()
            for chunk in response.iter_content(chunk_size=8192):
                body.extend(chunk)
                if len(body) > 32768:
                    log.warning("circle_turn_provider_failed reason=response_too_large")
                    return None
            raw = json.loads(body)
        result = []
        for server in raw.get("iceServers", []):
            urls = server.get("urls", [])
            if isinstance(urls, str):
                urls = [urls]
            urls = [u for u in urls if isinstance(u, str)
                    and re.fullmatch(r"stun:stun\.cloudflare\.com:(?:3478|443)|turns?:turn\.cloudflare\.com:(?:3478|443|5349|80)(?:\?transport=(?:udp|tcp))?", u)]
            stun = [u for u in urls if u.startswith("stun:")]
            turn = [u for u in urls if u.startswith(("turn:", "turns:"))]
            if stun:
                result.append({"urls": stun})
            if turn and isinstance(server.get("username"), str) and server["username"] and isinstance(server.get("credential"), str) and server["credential"]:
                result.append({"urls": turn, "username": server["username"], "credential": server["credential"]})
        if any("credential" in server for server in result):
            log.info("circle_turn_provider_issued server_count=%s", len(result))
            return result
        log.warning("circle_turn_provider_failed reason=no_relay_credentials")
    except Exception as exc:
        # Do not log key IDs, provider response, credentials, or request URLs.
        log.warning("circle_turn_provider_failed error_type=%s", type(exc).__name__)
    return None


def get_ice_servers(call_id, identity_id):
    """Caller must authenticate and authorize the active call before invoking."""
    key = (str(call_id), str(identity_id))
    now = time.monotonic()
    with _lock:
        cached = _cache.get(key)
        if cached and cached[0] > now:
            _cache.move_to_end(key)
            return cached[1]
        # Reserve briefly before issuing, including on provider failure.
        _cache[key] = (now + 6, None)
        _cache.move_to_end(key)
        while len(_cache) > _MAX:
            _cache.popitem(last=False)
    servers = _request_servers()
    if servers:
        with _lock:
            _cache[key] = (now + TTL - 300, servers)
            _cache.move_to_end(key)
            while len(_cache) > _MAX:
                _cache.popitem(last=False)
    return servers
