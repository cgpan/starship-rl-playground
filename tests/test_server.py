"""The server behind the 3D viewer."""

import http.client
import json
import threading

import pytest

from starship_rl.server import ViewerServer
from starship_rl.training.replay import unpack


@pytest.fixture(scope="module")
def server(small_runs):
    server = ViewerServer(small_runs, current="small-1")
    server.start()
    yield server
    server.stop()


def get(server, path, host=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    connection.request("GET", path, headers={"Host": host} if host else {})
    answer = connection.getresponse()
    body = answer.read()
    connection.close()
    return answer, body


def get_json(server, path):
    answer, body = get(server, path)
    return answer.status, json.loads(body)


def test_the_page_and_its_files_are_served(server):
    for path, kind in (
        ("/", "text/html"),
        ("/main.js", "text/javascript"),
        ("/vendor/three.min.js", "text/javascript"),
        ("/style.css", "text/css"),
        ("/icon.svg", "image/svg+xml"),
    ):
        answer, body = get(server, path)
        assert answer.status == 200 and answer.getheader("Content-Type").startswith(kind)
        assert int(answer.getheader("Content-Length")) == len(body) > 100


def test_runs_are_described(server):
    status, listing = get_json(server, "/api/runs")
    assert status == 200 and listing["current"] == "small-1"
    assert listing["runs"][0]["name"] == "small-1" and listing["runs"][0]["versions"] == 4
    _, run = get_json(server, "/api/runs/small-1")
    assert run["info"]["status"] == "finished" and run["latest"]["update"] == 4
    assert set(run["versions"][0]["score"]) >= {"landed", "reward", "touchdown_speed", "outcomes"}
    _, about = get_json(server, "/api/runs/small-1/about")
    assert about["challenge"]["number"] == 1
    assert {entry["label"] for entry in about["vehicle"]} == {"published", "estimate", "assumption"}


def test_replays_are_served_and_flown_again_in_other_winds(server, small_runs):
    answer, body = get(server, "/api/runs/small-1/replay/2")
    assert answer.status == 200 and answer.getheader("Content-Encoding") == "gzip"
    calm, _ = unpack(body)

    found = {}
    asking = threading.Thread(
        target=lambda: found.update(answer=get(server, "/api/runs/small-1/replay/2?wind=7"))
    )
    asking.start()
    server.work(wait=10)  # PyTorch work happens here, on the main thread
    asking.join(10)
    answer, body = found["answer"]
    windy, _ = unpack(body)
    assert answer.status == 200
    assert windy["wind"][0] == [-7.0, 0.0, 0.0] and calm["wind"][0] == [0.0, 0.0, 0.0]
    assert (small_runs / "small-1" / "replays" / "0002-wind7.bin.gz").exists()
    # The second time it comes from the file, with nobody calling work().
    assert get(server, "/api/runs/small-1/replay/2?wind=7")[1] == body


@pytest.mark.parametrize(
    "path",
    [
        "/nothing.js",
        "/../cli.py",
        "/%2e%2e/cli.py",
        "/..%2fcli.py",
        "/..%5ccli.py",
        "/vendor/../../server/app.py",
        "//etc/passwd",
        "/vendor",
        "/api/runs/nope",
        "/api/runs/../runs/nope",
        "/api/runs/small-1/replay/99",
        "/api/runs/small-1/replay/-1",
        "/api/runs/small-1/replay/1?wind=nan",
        "/api/runs/small-1/replay/1?wind=storm",
        "/api/elsewhere",
    ],
)
def test_everything_else_is_refused(server, path):
    status, answer = get_json(server, path)
    assert status == 404 and answer["error"]


def test_only_this_computer_is_answered(server):
    assert server._http.server_address[0] == "127.0.0.1"
    # A page elsewhere could point its own name at 127.0.0.1. The Host header gives it away.
    assert get(server, "/api/runs", host="evil.example")[0].status == 403
    assert get(server, "/api/runs", host=f"localhost:{server.port}")[0].status == 200


def test_a_run_cut_short_does_not_look_busy(server, small_runs):
    file = small_runs / "small-1" / "run.json"
    original = file.read_text(encoding="utf-8")
    file.write_text(original.replace('"finished"', '"training"'), encoding="utf-8")
    try:
        assert get_json(server, "/api/runs/small-1")[1]["info"]["status"] == "stopped"
        server.training = "small-1"
        assert get_json(server, "/api/runs/small-1")[1]["info"]["status"] == "training"
    finally:
        server.training = None
        file.write_text(original, encoding="utf-8")


def test_two_viewers_use_different_ports(server, small_runs):
    other = ViewerServer(small_runs)
    assert other.port != server.port
    other._http.server_close()


def test_a_closed_browser_tab_leaves_no_traceback(server, capfd):
    def after(problem):
        try:
            raise problem
        except type(problem):
            server._http.handle_error(None, ("127.0.0.1", 1))
        return capfd.readouterr().err

    assert after(ConnectionResetError()) == ""
    assert "ZeroDivisionError" in after(ZeroDivisionError())
