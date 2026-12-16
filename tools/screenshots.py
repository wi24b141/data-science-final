"""Save the three app screenshots for the report in figures/.

Development only. Needs the artifacts and playwright:
    pip install playwright
    playwright install chromium
    python tools/screenshots.py
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ART, FIGURES = ROOT / "artifacts", ROOT / "figures"
LASER, NO_RULE = "S00005", "TCM"  # Picojoie Laser, Acupuncture Treatment


def pick_client() -> str:
    """A Laser & Device client with laser visits and several earlier product purchases."""
    clients = pd.read_csv(ART / "client_segments.csv", index_col="customer_code")
    clients = clients.join(pd.read_csv(ART / "client_history.csv", index_col="customer_code"))
    fits = clients[(clients["persona"] == "Laser & Device Clients") & (clients["prior_retail_visits"] >= 2)
                   & (clients["RFM_Tier"] == "Champion")]
    return fits.sort_values("last_product_date", ascending=False).index[0]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, seconds: int = 60):
    for _ in range(seconds * 2):
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"streamlit did not start at {url}")


def settle(page: Page):
    """Wait until the app has finished its rerun."""
    page.wait_for_timeout(700)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')")
    page.wait_for_timeout(500)


def open_app(page: Page, url: str):
    page.goto(url)
    page.get_by_text("Choose at least one treatment").wait_for()
    settle(page)


def choose(page: Page, widget_key: str, text: str):
    """Pick one option of a selectbox or multiselect by typing its name."""
    page.locator(f".st-key-{widget_key} input").first.click()
    page.keyboard.type(text)
    page.get_by_role("option", name=text).first.click()
    page.keyboard.press("Escape")
    settle(page)


def save(page: Page, name: str):
    page.mouse.move(5, 895)
    page.screenshot(path=FIGURES / name)
    print(f"saved figures/{name}")


def main():
    names = pd.read_csv(ART / "items.csv", index_col="item_code")["item_name"]
    client = pick_client()
    url = f"http://localhost:{(port := free_port())}"
    with tempfile.TemporaryDirectory() as tmp:
        server = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true",
             "--server.port", str(port), "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env=os.environ | {"SALON_PILOT_LOG": str(Path(tmp) / "pilot_log.csv")},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_for(url)
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 900})

                open_app(page, url)
                page.locator(".st-key-code input").fill(client)
                page.keyboard.press("Enter")
                settle(page)
                choose(page, "treatments", names[LASER])
                save(page, "app_1_laser_client.png")

                choose(page, f"persona_{client}", "Prepaid Package Redeemers")
                save(page, "app_2_persona_switch.png")

                open_app(page, url)
                choose(page, "treatments", names[NO_RULE])
                save(page, "app_3_walkin_no_rule.png")
                browser.close()
        finally:
            server.terminate()
            server.wait()
    print(f"customer code in screenshots 1 and 2: {client} (screenshot 3 is a walk-in)")


if __name__ == "__main__":
    main()
