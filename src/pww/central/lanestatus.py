"""Answer standing lanes between runs: "idle" (come back later) or "closed" (stop).

    python3 src/pww/central/lanestatus.py --port 29514             # idle
    python3 src/pww/central/lanestatus.py --port 29514 --closed    # federation over

(A plain file, standard library only: `-m pww.central.lanestatus` also works but
imports the package, i.e. torch.)

Runs on the aggregator VM on the round server's port whenever NO round server is
running there (the two cannot share the port; stop this before starting a run, start
it again after). While a run is live the round server answers `GET /run` itself.

Why it exists: once a run ends, the round server exits and a standing lane's probe
gets "connection refused" -- indistinguishable from a network blip, so the lane can
only back off and retry until its own PWW_CHAIN_MAX_IDLE runs out. This process lets
the central node say the two things a lane needs to know without anyone logging in
to the site: "nothing now, try again later" and "the federation is closed, stop".

Same token as the round server ($DARL_TOKEN, X-DARL-Token header). Standard library
only. The state can be flipped without a restart: `--state-file` is re-read on every
request, so `echo closed > runs/lane_state` closes the federation for every lane at
its next probe.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATES = ("idle", "closed")


def current_state(default: str, state_file: Path | None) -> str:
    if state_file is not None:
        try:
            text = state_file.read_text().strip().lower()
        except OSError:
            text = ""
        if text in STATES:
            return text
    return default


def make_handler(token: str, default: str, state_file: Path | None, message: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):        # noqa: A003
            return

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):                          # noqa: N802
            if self.path.startswith("/health"):
                self._send(200, {"ok": True, "lanestatus": True})
                return
            if self.path.startswith("/run"):
                if token and not hmac.compare_digest(self.headers.get("X-DARL-Token", ""), token):
                    self._send(401, {"error": "bad token"})
                    return
                body = {"state": current_state(default, state_file)}
                if message:
                    body["message"] = message
                self._send(200, body)
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):                         # noqa: N802
            # A lane that reaches /join or /poll here thinks a run is live; tell it
            # plainly that there is none instead of a 404 it would retry.
            self._send(503, {"error": "no run is being served; this is pww.central.lanestatus"})

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, required=True,
                    help="the round server's port (flower-port, its historical name, in the aggregator yaml)")
    ap.add_argument("--closed", action="store_true", help="answer 'closed' instead of 'idle'")
    ap.add_argument("--state-file", type=Path, default=None,
                    help="file holding 'idle' or 'closed', re-read per request; overrides --closed")
    ap.add_argument("--message", default="", help="free text passed to lanes (logged by the link)")
    args = ap.parse_args(argv)

    token = os.environ.get("DARL_TOKEN", "")
    default = "closed" if args.closed else "idle"
    httpd = ThreadingHTTPServer(
        (args.host, args.port), make_handler(token, default, args.state_file, args.message))
    httpd.daemon_threads = True
    print(f"lanestatus on http://{args.host}:{args.port} | default {default} | "
          f"state file {args.state_file or '-'} | token {'enforced' if token else 'DISABLED'}",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
