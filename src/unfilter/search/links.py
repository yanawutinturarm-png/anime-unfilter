"""Manual-search URLs for ascii2d, IQDB and Google Lens.

These sites have no API we are allowed to automate (CLAUDE.md: only trace.moe and SauceNAO),
so we only build links for the user to open in a browser.
"""

from dataclasses import dataclass
from urllib.parse import quote

# Pages where you drag the image in yourself when it has no public URL.
UPLOAD_PAGES = {
    "ascii2d": "https://ascii2d.net/",
    "IQDB": "https://iqdb.org/",
    "Google Lens": "https://lens.google.com/",
    "SauceNAO": "https://saucenao.com/",
    "trace.moe": "https://trace.moe/",
}
# Same services, searching an image that is already online. {} = the encoded image URL.
BY_URL = {
    "ascii2d": ("https://ascii2d.net/search/url/{}", "color + feature search, good for fan art"),
    "IQDB": ("https://iqdb.org/?url={}", "booru mirrors (Danbooru, Gelbooru, ...)"),
    "Google Lens": ("https://lens.google.com/uploadbyurl?url={}", "general web search"),
    "SauceNAO": ("https://saucenao.com/search.php?url={}", "web version of the API search"),
    "trace.moe": ("https://trace.moe/?url={}", "web version, with video preview"),
}


@dataclass(frozen=True)
class ManualLink:
    service: str
    url: str
    how: str
    by_url: bool  # True: opens results directly; False: upload page


def manual_links(image_url: str | None = None) -> list[ManualLink]:
    """Links for manual reverse search; by-URL links when the image is online."""
    if not image_url:
        return [
            ManualLink(name, page, "upload the image yourself (drag it onto the page)", False)
            for name, page in UPLOAD_PAGES.items()
        ]
    if not image_url.startswith(("http://", "https://")):
        raise ValueError(f"source URL must start with http:// or https://, got {image_url!r}")
    encoded = quote(image_url, safe="")  # encode everything, incl. '/', '?' and '&'
    return [
        ManualLink(name, template.format(encoded), how, True)
        for name, (template, how) in BY_URL.items()
    ]
