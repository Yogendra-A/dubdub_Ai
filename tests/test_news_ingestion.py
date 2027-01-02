import json
from datetime import UTC, date, datetime

from crossword_engine.news import DailyNewsCorpus
from crossword_engine.news_ingestion import SourceIngestion, topic_counts, write_url_manifest

PIB_INDEX = '<a href="PressReleasePage.aspx?PRID=999">Current Affairs Release</a>'
PIB_DETAIL = """
<h1 id="Titleh2">Current Affairs Release</h1>
<div class="i57-meta"><strong>Posted On:</strong> 29 DEC 2026 3:17PM</div>
<div id="pibReleaseBody"><p style="font-size:16px">Complete government release text.</p></div>
"""
ARCHIVE = """
<article><h2><a href="/{slug}/">{title}</a></h2>
<time datetime="2026-12-29T09:00:00+00:00">December 29, 2026 9:00 AM</time></article>
"""
DETAIL = """
<article><h1>{title}</h1><time datetime="2026-12-29T09:00:00+00:00"></time>
<div class="entry-content"><p>Complete Newsonair article text.</p></div></article>
"""


def test_combined_importer_logs_zero_topics_and_manifest_excludes_bodies(tmp_path):
    pages = {
        "https://www.pib.gov.in/AllReleasem.aspx?lang=1&reg=1&day=29&month=12&year=2026": PIB_INDEX,
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=999": PIB_DETAIL,
        "https://newsonair.gov.in/category/sports/": ARCHIVE.format(
            slug="sports", title="Sports item"
        ),
        "https://newsonair.gov.in/category/entertainment/": ARCHIVE.format(
            slug="entertainment", title="Entertainment item"
        ),
        "https://newsonair.gov.in/category/sports/page/2/": "",
        "https://newsonair.gov.in/category/entertainment/page/2/": "",
        "https://newsonair.gov.in/sports/": DETAIL.format(title="Sports item"),
        "https://newsonair.gov.in/entertainment/": DETAIL.format(title="Entertainment item"),
    }
    importer = SourceIngestion(fetch_html=pages.__getitem__)

    corpus = importer.fetch_corpus(date(2026, 12, 29))
    counts = topic_counts(corpus)
    manifest_path = tmp_path / "news_url_manifest.json"
    write_url_manifest(manifest_path, {corpus.news_date: corpus})

    assert counts == {"sports": 1, "entertainment": 1, "current_affairs": 1, "other": 0}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["dates"][0]["date"] == "2026-12-29"
    assert all(set(article) == {"title", "url"} for article in payload["dates"][0]["articles"])
    assert "Complete government release text" not in manifest_path.read_text(encoding="utf-8")


def test_pib_releases_are_classified_and_current_affairs_are_capped():
    index = "".join(
        f'<a href="PressReleasePage.aspx?PRID={number}">Release {number}</a>'
        for number in range(12)
    )
    pages = {
        "https://www.pib.gov.in/AllReleasem.aspx?lang=1&reg=1&day=29&month=12&year=2026": index,
        "https://newsonair.gov.in/category/sports/": "",
        "https://newsonair.gov.in/category/entertainment/": "",
    }
    for number in range(12):
        title = "Cricket tournament update" if number == 0 else f"Government release {number}"
        pages[f"https://www.pib.gov.in/PressReleasePage.aspx?PRID={number}"] = PIB_DETAIL.replace(
            "Current Affairs Release", title
        ).replace("PRID=999", f"PRID={number}")
    importer = SourceIngestion(fetch_html=pages.__getitem__)

    corpus = importer.fetch_corpus(date(2026, 12, 29))

    assert sum(article.topic == "current_affairs" for article in corpus.articles) == 10
    assert sum(article.topic == "sports" for article in corpus.articles) == 1


def test_fetch_or_load_corpora_reuses_date_cache(tmp_path):
    from crossword_engine.news_ingestion import fetch_or_load_corpora

    class Importer:
        calls = 0

        def fetch_corpus(self, news_date):
            self.calls += 1
            return DailyNewsCorpus(
                corpus_id="cached",
                news_date=news_date,
                provider="mock",
                retrieved_at=datetime(2026, 12, 29, tzinfo=UTC),
                articles=[],
            )

    importer = Importer()
    news_date = date(2026, 12, 29)
    first = fetch_or_load_corpora(importer, (news_date,), tmp_path)
    second = fetch_or_load_corpora(importer, (news_date,), tmp_path)

    assert importer.calls == 1
    assert first == second
