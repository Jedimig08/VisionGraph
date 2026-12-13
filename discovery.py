"""Locate the CommandHub.

Discovery uses mDNS when ``zeroconf`` is available, and falls back to an
explicit static URL (``--hub-url`` on the PC, ``127.0.0.1`` on the phone).  The
module never blocks or prompts at import time.
"""

from threading import Event
from pathlib import Path

try:  # zeroconf is optional; the phone installs without it
    from zeroconf import ServiceBrowser, Zeroconf

    ZEROCONF_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on minimal installs
    ServiceBrowser = None
    Zeroconf = None
    ZEROCONF_AVAILABLE = False


LOCAL_HUB_URL = "http://127.0.0.1:8080"

hub_url = "no url"
hub_found = Event()
LAST_HUB_FILE = Path.home() / ".config" / "visiongraph" / "last_hub_url"
saved_url_selected = False
_static_url = None


def use_static_url(url):
    """Pin discovery to a known CommandHub URL instead of searching mDNS."""
    global hub_url, saved_url_selected, _static_url
    if not url.startswith(("http://", "https://")):
        raise ValueError("CommandHub URL must start with http:// or https://")
    _static_url = url.rstrip("/")
    hub_url = _static_url
    saved_url_selected = True


def load_last_hub_url():
    try:
        url = LAST_HUB_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return url if url.startswith(("http://", "https://")) else None


def remember_hub_url(url=None):
    url = url or hub_url
    if not url.startswith(("http://", "https://")):
        return
    LAST_HUB_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_HUB_FILE.write_text(url, encoding="utf-8")


def app_url():
    return hub_url


class MyListener:
    def add_service(self, zc, type_, name):
        global hub_url
        info = zc.get_service_info(type_, name)

        if info:
            addresses = info.parsed_addresses()

            if addresses:
                ip = addresses[0]

                print(f"{name}")
                print(f"IP: {ip}")
                print(f"Port: {info.port}")

                url = f"http://{ip}:{info.port}"
                print(url)

                normalized_name = name.casefold().replace("-", "")
                if "commandhub" in normalized_name:
                    hub_url = url
                    print(f"Set hub_url to {hub_url}")
                    hub_found.set()

    def remove_service(self, zc, type_, name):
        pass

    def update_service(self, zc, type_, name):
        pass


def discover():
    global hub_url, saved_url_selected
    if not ZEROCONF_AVAILABLE:
        if hub_url.startswith(("http://", "https://")):
            print(f"mDNS discovery unavailable; keeping {hub_url}")
            return
        raise RuntimeError(
            "mDNS discovery is unavailable (zeroconf not installed); "
            "pass --hub-url with the CommandHub address"
        )
    hub_url = "no url"
    saved_url_selected = False
    hub_found.clear()
    zc = Zeroconf()
    browser = ServiceBrowser(
        zc,
        "_http._tcp.local.",
        MyListener()
    )
    print("Searching for local HTTP services...")
    try:
        hub_found.wait()
    finally:
        zc.close()


def choose_hub():
    global hub_url, saved_url_selected
    if _static_url:
        hub_url = _static_url
        saved_url_selected = True
        print(f"Using CommandHub URL: {hub_url}")
        return
    saved_url = load_last_hub_url()
    if saved_url:
        hub_url = saved_url
        saved_url_selected = True
        print(f"Using saved CommandHub URL: {hub_url}")
        return
    discover()
