"""The 3D page in a real browser. Needs playwright and an installed Google Chrome."""

import pytest

pytest.importorskip("playwright")

from playwright.sync_api import expect, sync_playwright  # noqa: E402

from starship_rl.server import ViewerServer  # noqa: E402


@pytest.fixture(scope="module")
def page(small_runs):
    """One page for all tests here, because drawing without a graphics card is slow."""
    server = ViewerServer(small_runs, current="small-1")
    server.start()
    problems = []
    with sync_playwright() as playwright:
        chrome = playwright.chromium.launch(
            channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        page = chrome.new_page(viewport={"width": 700, "height": 420})
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
        page.goto(server.url)
        expect(page.locator("#headline")).to_contain_text("of 8 flights landed", timeout=20_000)
        yield page
        chrome.close()
    server.stop()
    assert problems == []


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
            await new Promise((done) => { setTimeout(done, 1500); });
            delete gl.fenceSync;
            delete gl.getSyncParameter;
            return sent;
        }"""
    )
    gaps = [later - earlier for earlier, later in zip(pictures, pictures[1:], strict=False)]
    assert len(gaps) >= 2 and min(gaps) > 150


def test_tables_and_sources_are_one_click_away(page):
    page.locator("#open-table").click()
    expect(page.locator("#versions-table tbody tr")).to_have_count(4)
    page.locator("#table-dialog .close").click()
    page.locator("#open-about").click()
    about = page.locator("#about")
    expect(about).to_contain_text("not a validated model of Starship")
    for label in ("Published", "Estimate", "Assumption"):
        expect(about).to_contain_text(label)
