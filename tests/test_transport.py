"""The real transport, against a throwaway server on localhost."""

import gzip
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from inatcheck.client import urllib_transport

BODY = b'{"results": []}' * 50


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Accept-Encoding"))
            zipped = gzip.compress(BODY)
            body = {"/plain": BODY, "/cut": zipped[:-12]}.get(self.path, zipped)
            self.send_response(503 if self.path == "/busy" else 200)
            if self.path != "/plain":
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("path, status", [("/gzip", 200), ("/plain", 200), ("/busy", 503)])
def test_asks_for_gzip_and_returns_the_plain_body(server, path, status):
    base, seen = server
    got, _, body = urllib_transport(base + path, {"User-Agent": "t"}, 5)
    assert (got, body, seen) == (status, BODY, ["gzip"])


def test_cut_off_gzip_is_a_network_error(server):
    with pytest.raises(OSError):
        urllib_transport(server[0] + "/cut", {}, 5)
