"""Small client for the nptel.ac.in website (an Astro app).

There is no public API, but every lesson page embeds the data its front-end
component was rendered from (the ``props`` attribute of ``<astro-island>``).
Reading that is far sturdier than scraping the visible HTML, and it is where the
official transcript PDF link lives.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.request

# NPTEL and Google Drive reject urllib's default agent string.
UA = {"User-Agent": "Mozilla/5.0 (shyampatt-fetch)"}


def get_bytes(url: str, tries: int = 4, timeout: int = 600) -> bytes:
    """GET with retries: archive.nptel.ac.in answers 500 now and then."""
    url = url.replace(" ", "%20")
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                # A dropped connection can silently give a short body.
                expected = resp.headers.get("Content-Length")
                if expected and len(data) != int(expected):
                    raise IOError(f"short read {len(data)} of {expected}")
                return data
        except (urllib.error.URLError, IOError, TimeoutError) as exc:
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {tries} tries: {last}")


def _revive(value):
    """Undo Astro's prop serialisation, where each value is ``[type, value]``."""
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], int):
        kind, inner = value
        if kind == 0:
            if isinstance(inner, dict):
                return {k: _revive(v) for k, v in inner.items()}
            return inner
        if kind == 1:
            return [_revive(v) for v in inner]
        return inner
    if value == [0]:  # how ``undefined`` is encoded
        return None
    return value


def lesson_page(url: str) -> dict:
    """The data embedded in a lesson page."""
    page = get_bytes(url, timeout=60).decode("utf-8", "replace")
    data: dict = {}
    for match in re.finditer(r'<astro-island[^>]*?\sprops="([^"]*)"', page):
        props = json.loads(html.unescape(match.group(1)))
        data.update({k: _revive(v) for k, v in props.items()})

    return data


def site_licence(course_id: str) -> str | None:
    """The licence line in the site footer. Lesson pages have no footer; course pages do."""
    page = get_bytes(f"https://nptel.ac.in/courses/{course_id}", timeout=60).decode("utf-8", "replace")
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())
    found = re.search(r"Distributed under (Creative Commons [A-Za-z-]+)", text)
    return found.group(1) if found else None


def drive_download_url(view_url: str) -> str | None:
    """Turn a Google Drive ``/file/d/<id>/view`` link into a direct download."""
    match = re.search(r"/d/([\w-]+)", view_url) or re.search(r"[?&]id=([\w-]+)", view_url)
    if not match:
        return None
    return f"https://drive.google.com/uc?export=download&id={match.group(1)}"
