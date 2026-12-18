"""Open the viewer on a trace:  uv run python -m nnviz runs/dqn.jsonl [--port 8766] [--no-open]

Serves the viewer and the trace on localhost. The page re-reads the trace every few seconds, so
you can leave it open while training writes new records.
"""

import argparse
import time
from pathlib import Path

from nnviz.server import serve


def main():
    p = argparse.ArgumentParser(prog="python -m nnviz", description="Open the nnviz viewer on a trace file.")
    p.add_argument("trace", type=Path, help="a .jsonl file written by nnviz.Tracer")
    p.add_argument("--port", type=int, default=8766, help="first port to try (default 8766)")
    p.add_argument("--no-open", action="store_true", help="don't open a browser tab")
    a = p.parse_args()
    url = serve(a.trace, a.port, open_browser=not a.no_open)
    print(f"nnviz: {a.trace} at {url}  (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
