from datetime import date

import pytest

from crossword_engine.pib import PibFetchError, PibImporter

HTML = """
<div id="ContentPlaceHolder1_MinistryName">Ministry of Sports</div>
<h2 id="ContentPlaceHolder1_Titleh2">National Games Announced</h2>
<div id="ContentPlaceHolder1_PrDateTime">Posted On: 31 DEC 2026 4:46PM by PIB Delhi</div>
<span style="font-size:16px">The National Games will bring athletes together.</span>
<span style="font-size:16px">The event includes athletics and football.</span>
"""

CURRENT_HTML = """
<h1 id="Titleh2">IFFI Film Release</h1>
<div class="i57-meta"><strong>Posted On:</strong> 27 NOV 2026 3:17PM</div>
<div id="pibReleaseBody"><p style="font-size:16px">Film details from the official release.</p></div>
"""


def test_pib_parser_builds_date_valid_article(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return HTML.encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response())
    article = PibImporter().fetch_article(
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=123",
        expected_date=date(2026, 12, 31),
    )

    assert article.article_id == "pib-123"
    assert article.news_date == date(2026, 12, 31)
    assert article.publisher.startswith("Press Information Bureau")
    assert "athletes" in article.body


def test_pib_parser_rejects_wrong_date(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return HTML.encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response())
    with pytest.raises(PibFetchError, match="publication date mismatch"):
        PibImporter().fetch_article(
            "https://www.pib.gov.in/PressReleasePage.aspx?PRID=123",
            expected_date=date(2027, 1, 1),
        )


def test_pib_parser_accepts_current_release_layout(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return CURRENT_HTML.encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response())
    article = PibImporter().fetch_article(
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=456",
        expected_date=date(2026, 11, 27),
    )

    assert article.title == "IFFI Film Release"
    assert article.body == "Film details from the official release."


def test_pib_parser_rejects_non_pib_domain():
    with pytest.raises(PibFetchError, match="only pib.gov.in"):
        PibImporter().fetch_article(
            "https://example.com/press-release", expected_date=date(2026, 12, 31)
        )


def test_pib_importer_discovers_dated_release_links_with_mocked_html():
    index = """
    <a href="PressReleasePage.aspx?PRID=123">First release</a>
    <a href="/PressReleasePage.aspx?PRID=456">Second release</a>
    """
    importer = PibImporter(fetch_html=lambda _: index)

    records = importer.discover_urls(date(2026, 12, 31))

    assert records == [
        ("First release", "https://www.pib.gov.in/PressReleasePage.aspx?PRID=123"),
        ("Second release", "https://www.pib.gov.in/PressReleasePage.aspx?PRID=456"),
    ]
