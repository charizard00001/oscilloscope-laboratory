"""Smoke + interaction test for the Oscilloscope Laboratory Streamlit app."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = Path(__file__).parent / "test_artifacts"
OUT.mkdir(exist_ok=True)

results: list[dict] = []


def record(name: str, ok: bool, detail: str = ""):
    results.append({"name": name, "ok": ok, "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1500, "height": 1000})
        page = ctx.new_page()

        console_msgs: list[str] = []
        page.on("console", lambda m: console_msgs.append(f"{m.type}: {m.text}"))
        page.on("pageerror", lambda e: console_msgs.append(f"pageerror: {e}"))

        # ---- 1. Initial load ------------------------------------------------
        page.goto(URL, wait_until="domcontentloaded")
        # Streamlit hydrates over a websocket — wait for actual main-column content
        page.wait_for_selector("text=Begin by depositing", timeout=90_000)
        page.wait_for_load_state("networkidle", timeout=60_000)
        time.sleep(1.0)
        page.screenshot(path=str(OUT / "01_landing.png"), full_page=True)

        title_visible = page.locator("text=Oscilloscope").first.is_visible()
        record("Landing page renders masthead", title_visible)

        lede_visible = page.locator("text=Begin by depositing").first.is_visible()
        record("Empty-state lede shown before any audio", lede_visible)

        # Sidebar controls present (text appears in sidebar markdown)
        sidebar = page.locator('[data-testid="stSidebar"]')
        for label in ["Specimen", "Window", "Decomposition", "load demo tone"]:
            found = sidebar.get_by_text(label, exact=False).first.is_visible()
            record(f"Sidebar shows '{label}'", found)

        # ---- 2. Load the demo tone -----------------------------------------
        page.get_by_role("button", name=re.compile("load demo tone", re.I)).click()
        # Wait for the analysis to render — § 04 metrics appear last
        page.wait_for_selector("text=Reconstruction Audit", timeout=60_000)
        page.wait_for_load_state("networkidle", timeout=60_000)
        time.sleep(1.0)  # let final plots paint
        page.screenshot(path=str(OUT / "02_demo_loaded.png"), full_page=True)

        for sec in ["The Specimen", "Decomposition", "Components as Waveforms",
                    "Reconstruction Audit", "Spectral Surgery"]:
            ok = page.locator(f"text={sec}").first.is_visible()
            record(f"Section rendered: {sec}", ok)

        # Audio players
        n_audio = page.locator("audio").count()
        record("At least one <audio> player present", n_audio >= 1, f"count={n_audio}")

        # SNR metric should be very high (full IDFT)
        # Streamlit metrics render the value in [data-testid=stMetricValue]
        metric_values = page.locator('[data-testid="stMetricValue"]').all_inner_texts()
        record("Metric values rendered", len(metric_values) >= 4,
               f"values={metric_values[:6]}")

        # Parse the "Full IDFT · SNR" value (second metric).
        snr_ok = False
        snr_detail = ""
        try:
            snr_text = metric_values[1]  # "152.2 dB"
            snr_val = float(snr_text.split()[0])
            snr_ok = snr_val > 100
            snr_detail = f"SNR={snr_val} dB"
        except Exception as e:
            snr_detail = f"could not parse: {e}"
        record("Full-IDFT SNR > 100 dB (round-trip near-exact)", snr_ok, snr_detail)

        # ---- 3. Tabs in Spectral Surgery -----------------------------------
        # The tab list has Remove / Solo / Pure tone — click Pure tone.
        try:
            page.get_by_role("tab", name=re.compile("Pure tone", re.I)).click()
            page.wait_for_load_state("networkidle", timeout=20_000)
            time.sleep(0.6)
            page.screenshot(path=str(OUT / "03_pure_tone_tab.png"), full_page=True)
            tone_panel = page.locator("text=Synthesize and audition").first.is_visible()
            record("Pure-tone tab opens & shows synth controls", tone_panel)
        except Exception as e:
            record("Pure-tone tab opens", False, str(e))

        # Solo bands tab
        try:
            page.get_by_role("tab", name=re.compile("Solo bands", re.I)).click()
            page.wait_for_load_state("networkidle", timeout=20_000)
            time.sleep(0.6)
            page.screenshot(path=str(OUT / "04_solo_tab.png"), full_page=True)
            solo_ok = page.locator("text=Pass-band").first.is_visible()
            record("Solo-bands tab opens & shows pass-band slider", solo_ok)
        except Exception as e:
            record("Solo-bands tab opens", False, str(e))

        # Remove bands tab
        try:
            page.get_by_role("tab", name=re.compile("Remove bands", re.I)).click()
            page.wait_for_load_state("networkidle", timeout=20_000)
            time.sleep(0.6)
            page.screenshot(path=str(OUT / "05_remove_tab.png"), full_page=True)
            rm_ok = page.locator("text=Number of bands").first.is_visible()
            record("Remove-bands tab opens & shows controls", rm_ok)
        except Exception as e:
            record("Remove-bands tab opens", False, str(e))

        # ---- 4. Console errors ---------------------------------------------
        bad = [m for m in console_msgs if m.startswith(("error:", "pageerror:"))]
        # Filter out benign favicon / network noise
        bad = [m for m in bad if "favicon" not in m and "manifest" not in m]
        record("No JavaScript errors in console", len(bad) == 0,
               f"errors={bad[:3]}" if bad else "")

        browser.close()

    # ---- Report ------------------------------------------------------------
    passed = sum(r["ok"] for r in results)
    total = len(results)
    print(f"\n=== {passed}/{total} checks passed ===")
    (OUT / "report.json").write_text(json.dumps(results, indent=2))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
