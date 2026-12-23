"""Serves the 3D viewer and the runs folder to your own browser, and to nothing else.

It listens on 127.0.0.1 only. It never changes a run, with one exception: asking for a version in a
different wind makes it fly that version again and keep the recording.

Web requests arrive on other threads, but PyTorch work must stay on the main one (Apple GPUs insist
on it). So such requests wait in a queue until the main thread calls :meth:`ViewerServer.work`.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import parse_qs, unquote, urlsplit

from ..envs import OUTCOMES, get_challenge
from ..sim import Vehicle
from ..training.agent_file import load_agent_file
from ..training.replay import pack
from ..training.runs import RunFolder, list_runs
from ..training.trainer import Reflyer

VIEWER_FILES = Path(__file__).resolve().parent.parent / "viewer"
# Spelled out because Windows sometimes tells browsers that .js files are plain text.
FILE_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
}
CONTENT_POLICY = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:"
FIRST_PORT = 8765
STRONGEST_WIND = 30.0  # m/s
REFLIGHT_PATIENCE = 180  # s


@dataclass
class _Request:
    """A version somebody wants to see in a different wind."""

    run: RunFolder
    version: int
    wind: float
    done: threading.Event = field(default_factory=threading.Event)
    error: str = ""


class ViewerServer:
    def __init__(self, runs: Path, current: str | None = None, port: int | None = None):
        self.runs = Path(runs)
        self.current = current  # the run to open first
        self.training: str | None = None  # the run being trained by this program
        self._requests: queue.Queue[_Request] = queue.Queue()
        self._http = _listen(port, self._handler())
        self.port = self._http.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def work(self, wait: float = 0.0) -> None:
        """Do the flying that browsers asked for. Call this often from the main thread."""
        try:
            request = self._requests.get(timeout=wait) if wait else self._requests.get_nowait()
        except queue.Empty:
            return
        try:
            _fly_again(request.run, request.version, request.wind)
        except Exception as problem:  # the browser shows it; training must go on
            request.error = str(problem) or type(problem).__name__
        request.done.set()

    # -------------------------------------------------------------- Answers

    def _runs(self) -> dict:
        runs = []
        for run in list_runs(self.runs):
            info = run.info()
            versions = run.versions()
            if versions:
                runs.append(
                    {
                        "name": run.name,
                        "challenge": info["challenge"],
                        "status": self._status(run, info),
                        "started": info["started"],
                        "versions": len(versions),
                    }
                )
        return {"runs": runs, "current": self.current}

    def _status(self, run: RunFolder, info: dict) -> str:
        """A run that says "training" but isn't ours was cut short, for example by a crash."""
        if info["status"] == "training" and run.name != self.training:
            return "stopped"
        return info["status"]

    def _run(self, run: RunFolder) -> dict:
        info = run.info()
        info["status"] = self._status(run, info)
        updates = run.updates()
        return {
            "info": info,
            "versions": run.versions(),
            "latest": updates[-1] if updates else None,
        }

    def _about(self, run: RunFolder) -> dict:
        challenge = get_challenge(run.info()["challenge"])
        return {
            "challenge": asdict(challenge),
            "vehicle": [asdict(entry) for entry in Vehicle(run.vehicle_file).entries.values()],
            "outcomes": OUTCOMES,
        }

    def _replay(self, run: RunFolder, version: int, wind: float | None) -> Path:
        if not run.replay_file(version).exists():
            raise _NotFound(f"{run.name} has no version {version}.")
        if wind is None:
            return run.replay_file(version)
        wind = round(min(max(wind, 0.0), STRONGEST_WIND), 1)
        file = run.replay_file(version, wind)
        if not file.exists():
            request = _Request(run, version, wind)
            self._requests.put(request)
            if not request.done.wait(REFLIGHT_PATIENCE):
                raise _Failed("Flying this version again took too long. Please try again.")
            if request.error:
                raise _Failed(request.error)
        return file

    def _find(self, name: str) -> RunFolder:
        for run in list_runs(self.runs):
            if run.name == name:
                return run
        raise _NotFound(f"There is no run called {name}.")

    # -------------------------------------------------------------- HTTP

    def _handler(server):  # noqa: N805  (``self`` is the web request inside)
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                try:
                    self._route()
                except _NotFound as problem:
                    self._send_json({"error": str(problem)}, 404)
                except _Failed as problem:
                    self._send_json({"error": str(problem)}, 500)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self.close_connection = True  # the browser moved on
                except Exception as problem:  # for example, a run folder deleted by hand
                    self._send_json({"error": f"That did not work: {problem}"}, 500)

            def _route(self):
                # Refuse other host names, so that no web page can reach us by renaming itself.
                host = self.headers.get("Host", "").rsplit(":", 1)[0]
                if host not in ("127.0.0.1", "localhost"):
                    refusal = {"error": "This server only answers this computer."}
                    return self._send_json(refusal, 403)
                url = urlsplit(self.path)
                parts = [unquote(p) for p in url.path.split("/") if p]
                match parts:
                    case ["api", "runs"]:
                        self._send_json(server._runs())
                    case ["api", "runs", name]:
                        self._send_json(server._run(server._find(name)))
                    case ["api", "runs", name, "about"]:
                        self._send_json(server._about(server._find(name)))
                    case ["api", "runs", name, "replay", number] if number.isdigit():
                        wind = _number(parse_qs(url.query).get("wind", [None])[0])
                        file = server._replay(server._find(name), int(number), wind)
                        self._send(file.read_bytes(), "application/octet-stream", encoding="gzip")
                    case ["api", *_]:
                        raise _NotFound("There is nothing at this address.")
                    case _:
                        self._send_file(parts or ["index.html"])

            def _send_file(self, parts):
                file = VIEWER_FILES.joinpath(*parts).resolve()
                if not file.is_relative_to(VIEWER_FILES) or file.suffix not in FILE_TYPES:
                    raise _NotFound("There is nothing at this address.")
                if not file.is_file():
                    raise _NotFound("There is nothing at this address.")
                self._send(file.read_bytes(), FILE_TYPES[file.suffix])

            def _send_json(self, data, status=200):
                self._send(json.dumps(data).encode(), "application/json", status)

            def _send(self, body, kind, status=200, encoding=None):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", CONTENT_POLICY)
                if encoding:
                    self.send_header("Content-Encoding", encoding)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass  # keep the terminal for training news

        return Handler


class _NotFound(Exception):
    pass


class _Failed(Exception):
    pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two programs share a port. Elsewhere it is harmless.
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        # HTTPServer also looks up this computer's name here, which can take half a minute on a Mac.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        # Browsers cut connections when a tab is closed. That needs no traceback in the terminal.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def _listen(port: int | None, handler) -> _Server:
    """Open the port asked for, or the first free one."""
    if port is not None:
        return _Server(("127.0.0.1", port), handler)
    for candidate in range(FIRST_PORT, FIRST_PORT + 20):
        try:
            return _Server(("127.0.0.1", candidate), handler)
        except OSError:
            continue
    return _Server(("127.0.0.1", 0), handler)


def _fly_again(run: RunFolder, version: int, wind: float) -> None:
    file = run.replay_file(version, wind)
    if file.exists():  # somebody else asked for the same thing a moment ago
        return
    flights = run.info()["flights"]
    recording = Reflyer(run, load_agent_file(run.agent_file)).fly(version, wind, flights)
    run.save_replay(version, wind, pack(recording, version=version, set_wind=wind))


def _number(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        raise _NotFound(f"{text} is not a wind speed.") from None
    if value != value:  # NaN
        raise _NotFound("That is not a wind speed.")
    return value
