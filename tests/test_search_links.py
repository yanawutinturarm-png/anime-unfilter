"""Manual-search links (ascii2d, IQDB, Google Lens, ...). Pure string building, no network."""

import pytest

from unfilter.search.links import UPLOAD_PAGES, manual_links

URL = "https://i.pinimg.com/originals/ab/cd/ef/example image.jpg?x=1&y=2"
ENCODED = (
    "https%3A%2F%2Fi.pinimg.com%2Foriginals%2Fab%2Fcd%2Fef%2Fexample%20image.jpg%3Fx%3D1%26y%3D2"
)


def test_links_by_url_are_fully_encoded():
    links = {link.service: link.url for link in manual_links(URL)}
    assert links == {
        "ascii2d": f"https://ascii2d.net/search/url/{ENCODED}",
        "IQDB": f"https://iqdb.org/?url={ENCODED}",
        "Google Lens": f"https://lens.google.com/uploadbyurl?url={ENCODED}",
        "SauceNAO": f"https://saucenao.com/search.php?url={ENCODED}",
        "trace.moe": f"https://trace.moe/?url={ENCODED}",
    }
    assert all(link.by_url for link in manual_links(URL))


def test_without_url_gives_upload_pages():
    links = manual_links(None)
    assert [link.service for link in links] == list(UPLOAD_PAGES)
    assert all(not link.by_url for link in links)
    assert all("upload" in link.how for link in links)


@pytest.mark.parametrize("bad", ["C:/images/a.png", "ftp://host/a.png", "javascript:alert(1)"])
def test_rejects_non_http_urls(bad):
    with pytest.raises(ValueError, match="http"):
        manual_links(bad)
