"""Open the viewer on a trace:  uv run python -m nnviz runs/dqn.jsonl [--port 8765] [--no-open]

Serves the viewer and the trace on localhost. The page re-reads the trace every few
seconds, so you can leave it open while training writes new records.
"""

import argparse
import http.server
import webbrowser
from functools import partial
from pathlib import Path

VIEWER = Path(__file__).with_name("viewer.html")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, trace, **kwargs):
        self.trace = trace
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body, kind = VIEWER.read_bytes(), "text/html; charset=utf-8"
        elif path == "/trace.jsonl":
            body = self.trace.read_bytes() if self.trace.exists() else b""
            kind = "application/x-ndjson"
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

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser(prog="python -m nnviz", description="Open the nnviz viewer on a trace file.")
    p.add_argument("trace", type=Path, help="a .jsonl file written by nnviz.Tracer")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="don't open a browser tab")
    a = p.parse_args()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, trace=a.trace.resolve()))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"nnviz: {a.trace} at {url}  (Ctrl+C to stop)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
