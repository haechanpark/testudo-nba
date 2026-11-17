"""Testudo as a desktop app: starts the app's server quietly and shows it in its own
native window (Windows' built-in WebView2, the engine inside Edge). Closing the window
stops the server.

Started by the Testudo shortcut with pythonw (no console window). The shortcut runs your
main Python installation, so the window groups under the pinned shortcut on the taskbar;
this file adds the project's .venv packages itself.
"""
from __future__ import annotations

import site
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
ICON = ROOT / "assets" / "testudo-app.ico"
BG = "#090B10"

if SITE_PACKAGES.is_dir():
    site.addsitedir(str(SITE_PACKAGES))

import webview  # noqa: E402  (needs the .venv packages added above)

LOADING = f"""<!doctype html><html><body style="margin:0;height:100vh;display:flex;
align-items:center;justify-content:center;background:{BG};color:#8C96A8;
font:500 15px 'Segoe UI',sans-serif">Starting Testudo…</body></html>"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until_up(url: str, server: subprocess.Popen, timeout: float = 90) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if server.poll() is not None:            # the server quit (an error)
            return False
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1):
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> None:
    port = free_port()
    url = f"http://localhost:{port}"
    server = subprocess.Popen(
        [str(VENV_PYTHON), "-m", "streamlit", "run", "app.py",
         "--server.headless", "true", "--server.port", str(port)],
        cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    window = webview.create_window("Testudo", html=LOADING, width=1500, height=950,
                                   min_size=(900, 600), background_color=BG)

    def load_app():
        if wait_until_up(url, server):
            window.load_url(url)
        else:
            window.load_html(LOADING.replace(
                "Starting Testudo…", "Testudo couldn't start. Run run.bat to see the error."))

    try:
        webview.start(load_app, icon=str(ICON) if ICON.exists() else None)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
