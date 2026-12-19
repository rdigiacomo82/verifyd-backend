"""Validate and download public media URLs without trusting DNS redirects.

Used by the legacy direct-link analysis path. Does not change social-provider
clients. Each HTTP connection is made to an IP already checked as public;
HTTPS still validates the certificate and hostname of the original URL.
"""
from dataclasses import dataclass
import http.client
import ipaddress
import socket
import ssl
from urllib.parse import quote, urljoin, urlsplit


class PublicMediaError(ValueError):
    """Safe error message suitable for returning to the caller."""


@dataclass(frozen=True)
class PublicTarget:
    url: str
    scheme: str
    host: str
    port: int
    path: str
    addresses: tuple[str, ...]


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif (ip.sixtofour is not None or ip.teredo is not None
              or ip in ipaddress.ip_network("64:ff9b::/96")
              or ip in ipaddress.ip_network("64:ff9b:1::/48")):
            return False
    return (
        ip.is_global and not ip.is_multicast and not ip.is_reserved
        and not ip.is_loopback and not ip.is_link_local and not ip.is_unspecified
    )


def resolve_public_target(url: str) -> PublicTarget:
    try:
        if not isinstance(url, str) or not url or len(url) > 16384:
            raise ValueError
        if any(ord(c) <= 32 or ord(c) == 127 for c in url) or "\\" in url:
            raise ValueError
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError
        if parsed.username is not None or parsed.password is not None:
            raise ValueError
        if "%" in parsed.hostname:
            raise ValueError
        host = parsed.hostname.rstrip(".").encode("idna").decode("ascii").lower()
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        if port != (443 if parsed.scheme == "https" else 80) or not host:
            raise ValueError
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        addresses = tuple(dict.fromkeys(info[4][0] for info in infos))
        if not addresses or not all(_is_public(addr) for addr in addresses):
            raise ValueError
    except (ValueError, UnicodeError, OSError):
        raise PublicMediaError("Enter a valid public HTTP or HTTPS video URL.") from None
    path = quote(parsed.path or "/", safe="/:@!$&'()*+,;=-._~%")
    if parsed.query:
        path += "?" + quote(parsed.query, safe="/?:@!$&'()*+,;=-._~%[]")
    return PublicTarget(url, parsed.scheme, host, port, path, addresses)


def matches_platform(host: str, domains: tuple[str, ...]) -> bool:
    """Match only a platform's actual hostname or subdomain."""
    return any(host == d or host.endswith("." + d) for d in domains)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, target: PublicTarget, address: str, timeout: float):
        super().__init__(target.host, target.port, timeout=timeout)
        self._address = address

    def connect(self):
        self.sock = socket.create_connection((self._address, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, target: PublicTarget, address: str, timeout: float):
        super().__init__(target.host, target.port, timeout=timeout, context=ssl.create_default_context())
        self._address = address

    def connect(self):
        sock = socket.create_connection((self._address, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def _open_target(target: PublicTarget, timeout: float):
    connection_type = _PinnedHTTPSConnection if target.scheme == "https" else _PinnedHTTPConnection
    for address in target.addresses:
        conn = connection_type(target, address, timeout)
        try:
            conn.request("GET", target.path, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept-Encoding": "identity",
            })
            return conn, conn.getresponse()
        except ssl.SSLCertVerificationError:
            conn.close()
            raise PublicMediaError("The video server's HTTPS certificate could not be verified.") from None
        except (OSError, http.client.HTTPException):
            conn.close()
    raise PublicMediaError("Could not connect to the public video server.")


def download_public_media(target: PublicTarget, output_path: str, *, max_bytes: int,
                          timeout: float = 30, max_redirects: int = 5) -> None:
    """Stream one media file, revalidating every redirect and enforcing size."""
    if max_bytes <= 0:
        raise ValueError("Invalid download size limit")
    for hop in range(max_redirects + 1):
        conn, response = _open_target(target, timeout)
        try:
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if hop >= max_redirects or not location:
                    raise PublicMediaError("The video URL redirected too many times.")
                next_target = resolve_public_target(urljoin(target.url, location))
                if target.scheme == "https" and next_target.scheme != "https":
                    raise PublicMediaError("The video server redirected to an unencrypted connection.")
                target = next_target
                continue
            if response.status != 200:
                raise PublicMediaError(f"Could not download video (HTTP {response.status}). Make sure the URL points directly to a video file.")
            if "text/html" in (response.getheader("Content-Type") or "").lower():
                raise PublicMediaError("The URL returned a webpage, not a video file. Paste a direct video link or use a supported social platform.")
            if (response.getheader("Content-Encoding") or "identity").lower() != "identity":
                raise PublicMediaError("The video server returned unsupported content encoding.")
            content_length = response.getheader("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) < 0 or int(content_length) > max_bytes:
                        raise ValueError
                except ValueError:
                    raise PublicMediaError("The video exceeds your file size limit.") from None
            written = 0
            with open(output_path, "wb") as output:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise PublicMediaError("The video exceeds your file size limit.")
                    output.write(chunk)
            return
        except (OSError, http.client.HTTPException):
            raise PublicMediaError("The public video download was interrupted. Please try again.") from None
        finally:
            response.close()
            conn.close()
    raise PublicMediaError("The video URL redirected too many times.")
