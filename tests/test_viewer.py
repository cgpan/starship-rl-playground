"""The 3D page in a real browser. Needs playwright and an installed Google Chrome."""

import re
from contextlib import contextmanager

import pytest

pytest.importorskip("playwright")

from playwright.sync_api import expect, sync_playwright  # noqa: E402

from starship_rl.cli import main  # noqa: E402
from starship_rl.server import ViewerServer  # noqa: E402

from .conftest import STARTERS  # noqa: E402


@pytest.fixture(scope="module")
def chrome():
    with sync_playwright() as playwright:
        chrome = playwright.chromium.launch(
            channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        yield chrome
        chrome.close()


@contextmanager
def opened(chrome, runs, name):
    """The page on this run of eight flights. Checks at the end that nothing went wrong in it."""
    server = ViewerServer(runs, current=name)
    server.start()
    problems = []
    page = chrome.new_page(viewport={"width": 700, "height": 420})
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.goto(server.url)
    expect(page.locator("#headline")).to_contain_text("of 8 flights landed", timeout=20_000)
    yield page
    page.close()
    server.stop()
    assert problems == []


@pytest.fixture(scope="module")
def page(chrome, small_runs):
    """One page for most tests here, because drawing without a graphics card is slow."""
    with opened(chrome, small_runs, "small-1") as page:
        yield page


def test_versions_can_be_browsed_and_compared(page):
    page.locator("#version").focus()
    page.keyboard.press("Home")
    expect(page.locator("#version-text")).to_have_text("Version 0 of 3, 0 decisions")
    expect(page.locator("#headline")).to_contain_text("before any training")
    page.locator("#next").click()
    page.locator("#next").click()
    expect(page.locator("#headline")).to_contain_text("Version 2")
    page.locator("#compare").click()
    expect(page.locator("#headline > div")).to_have_count(2)
    expect(page.locator("#name-left")).to_contain_text("Version 0")
    expect(page.locator("#name-right")).to_contain_text("Version 2")
    assert "version=0&compare=2" in page.url
    page.reload()  # the address remembers what was on screen
    expect(page.locator("#headline > div")).to_have_count(2, timeout=20_000)


def test_the_flight_plays_and_a_rocket_can_be_followed(page):
    clock = page.locator("#time-text")
    before = clock.text_content()
    expect(clock).not_to_have_text(before, timeout=10_000)
    page.locator("#play").click()
    expect(page.locator("#play")).to_have_text("Play")
    page.locator("#camera").select_option("follow")
    middle = page.locator("#scene").bounding_box()  # where the followed rocket is
    page.mouse.click(middle["width"] / 2, middle["height"] / 2)
    card = page.locator("#card")
    expect(card).to_be_visible()
    expect(card).to_contain_text("Fuel")
    page.locator("#card-close").click()
    expect(card).to_be_hidden()
    expect(page.locator("#camera")).to_have_value("overview")


def test_a_slow_graphics_card_gets_a_break_after_every_picture(page):
    pictures = page.evaluate(
        """async () => {
            const gl = document.querySelector('#scene').getContext('webgl2');
            const sent = [];
            const fenceSync = gl.fenceSync.bind(gl);
            gl.fenceSync = (...how) => { sent.push(performance.now()); return fenceSync(...how); };
            // Pretend that every picture takes 100 ms.
            const drawing = () => performance.now() < sent.at(-1) + 100;
            gl.getSyncParameter = () => (drawing() ? gl.UNSIGNALED : gl.SIGNALED);
            // A computer without a graphics card may need a second for each of these pictures.
            const latest = performance.now() + 20000;
            while (sent.length < 4 && performance.now() < latest) {
                await new Promise((done) => { setTimeout(done, 50); });
            }
            delete gl.fenceSync;
            delete gl.getSyncParameter;
            return sent;
        }"""
    )
    gaps = [later - earlier for earlier, later in zip(pictures, pictures[1:], strict=False)]
    assert len(gaps) >= 3 and min(gaps) > 150


def test_tables_and_sources_are_one_click_away(page):
    page.locator("#open-table").click()
    expect(page.locator("#versions-table tbody tr")).to_have_count(4)
    page.locator("#table-dialog .close").click()
    page.locator("#open-about").click()
    about = page.locator("#about")
    expect(about).to_contain_text("One engine is always lit")
    expect(about).to_contain_text("not a validated model of Starship")
    for label in ("Published", "Estimate", "Assumption"):
        expect(about).to_contain_text(label)


def test_a_ship_can_be_watched_all_the_way_down_from_five_kilometres(chrome, tmp_path):
    pilot = str(STARTERS / "pilot.py")
    flight = ["fly", pilot, "--challenge", "4", "--show", "8", "--no-view", "--runs", str(tmp_path)]
    assert main(flight) == 0
    with opened(chrome, tmp_path, "pilot-1") as page:
        page.locator("#play").click()
        line, card = page.locator("#altitude-line"), page.locator("#card")

        def go_to(share):
            """Move the flight's slider to this share of the way."""
            page.locator("#time").evaluate(
                """(slider, share) => {
                    slider.value = 1000 * share;
                    slider.dispatchEvent(new Event('input'));
                }""",
                share,
            )

        go_to(0)
        expect(line).to_have_text(re.compile(r"^4,\d\d\d m up, falling at 2\d\d m/s$"))
        page.locator("#camera").select_option("follow")
        expect(card).to_contain_text(re.compile(r"Engines *off"))
        go_to(0.4)  # by now the air has slowed them down
        expect(line).to_have_text(re.compile(r"^1,\d\d\d m up, falling at (9|1[0-2])\d m/s$"))
        expect(card).to_contain_text(re.compile(r"Engines *off"))
        expect(card).to_contain_text(re.compile(r"Flaps *\d+, \d+, \d+, \d+% open"))
        go_to(1)
        expect(line).to_have_text("All flights are over")
        expect(card).to_contain_text("Landed")
