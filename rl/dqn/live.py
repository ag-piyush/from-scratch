"""A tiny local live view for training runs: serves a page and streams events to it.

Standard library only. The page connects to /events (server-sent events) and draws the run in
WebGL: CartPole for DQN (live.html, the default), the Q* fit for rl/q_regression, and the expert
playing next to its copy for rl/behaviour_cloning, and REINFORCE's policy with its learning curve
beside DQN's for rl/policy_gradient (each with its own page). rl/behaviour_cloning's fork, where
copies with different heads drive past a wall, draws on a plain canvas instead. Every event is also
kept in memory, so a page opened late still gets the whole run.
"""

import http.server
import json
import pathlib
import queue
import threading
import webbrowser

HTML = pathlib.Path(__file__).with_name("live.html")


class Live:
    def __init__(self, port=8765, page=HTML):
        self.subs, self.history, self.lock = [], [], threading.Lock()
        live = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = pathlib.Path(page).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    q = queue.Queue()
                    with live.lock:
                        backlog = list(live.history)
                        live.subs.append(q)
                    try:
                        for msg in backlog:
                            self.wfile.write(msg)
                        self.wfile.flush()
                        while True:
                            try:
                                self.wfile.write(q.get(timeout=15))
                            except queue.Empty:
                                self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        with live.lock:
                            live.subs.remove(q)
                else:
                    self.send_error(404)

        for p in range(port, port + 11):
            try:
                self.server = http.server.ThreadingHTTPServer(("127.0.0.1", p), Handler)
                break
            except OSError:
                if p == port + 10:
                    raise OSError(f"ports {port}-{p} are all in use; pass --port with a free one")
        if p != port:
            print(f"port {port} is busy (an earlier --live run still open?), using {p}")
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{p}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def send(self, event):
        msg = f"data: {json.dumps(event)}\n\n".encode()
        with self.lock:
            self.history.append(msg)
            for q in self.subs:
                q.put(msg)

    def open(self):
        print(f"live view: {self.url}")
        webbrowser.open(self.url)
