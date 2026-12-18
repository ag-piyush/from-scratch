"""Serve the viewer and a trace file on localhost. Standard library only.

serve() runs in a background thread, so a training script can call it and keep training while the
page watches the trace fill in (the page re-reads the file every few seconds).
"""

import http.server
import threading
import webbrowser
from pathlib import Path

VIEWER = Path(__file__).with_name("viewer.html")


def _handler(trace):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body, kind = VIEWER.read_bytes(), "text/html; charset=utf-8"
            elif path == "/trace.jsonl":
                body, kind = (trace.read_bytes() if trace.exists() else b""), "application/x-ndjson"
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(trace, port=8766, open_browser=True):
    """Start the viewer for `trace` in a background thread and return its URL. If `port` is busy
    (a --live page, or an earlier viewer), tries the next 10."""
    trace = Path(trace).resolve()
    for p in range(port, port + 11):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", p), _handler(trace))
            break
        except OSError:
            if p == port + 10:
                raise OSError(f"ports {port}-{p} are all in use; pass another port")
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{p}/"
    if open_browser:
        webbrowser.open(url)
    return url
