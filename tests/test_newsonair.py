from datetime import date

import pytest

from crossword_engine.newsonair import NewsOnAirFetchError, NewsonairImporter

SPORTS_ARCHIVE = """
<div id="post-1"><h2><a href="/sports-one/">Sports One</a></h2>
<time datetime="2026-12-29T09:00:00+00:00">December 29, 2026 9:00 AM</time></div>
<div id="post-2"><h2><a href="/sports-old/">Sports Old</a></h2>
<time datetime="2026-12-28T09:00:00+00:00">December 28, 2026 9:00 AM</time></div>
"""
ENTERTAINMENT_ARCHIVE = """
<article><h2><a href="/ent-one/">Entertainment One</a></h2>
<time datetime="2026-12-29T10:00:00+00:00">December 29, 2026 10:00 AM</time></article>
<article><h2><a href="/ent-old/">Entertainment Old</a></h2>
<time datetime="2026-12-28T10:00:00+00:00">December 28, 2026 10:00 AM</time></article>
"""
DETAIL = """
<article><h1>{title}</h1><time datetime="2026-12-29T09:00:00+00:00"></time>
<div class="entry-content"><p>Full article text with enough evidence.</p></div></article>
"""


def test_newsonair_importer_discovers_and_fetches_full_dated_articles() -> None:
    pages = {
        "https://newsonair.gov.in/category/sports/": SPORTS_ARCHIVE,
        "https://newsonair.gov.in/category/entertainment/": ENTERTAINMENT_ARCHIVE,
        "https://newsonair.gov.in/sports-one/": DETAIL.format(title="Sports One"),
        "https://newsonair.gov.in/ent-one/": DETAIL.format(title="Entertainment One"),
    }
    importer = NewsonairImporter(fetch_html=pages.__getitem__)

    corpus = importer.fetch_corpus(date(2026, 12, 29))

    assert len(corpus.articles) == 2
    assert {article.topic for article in corpus.articles} == {"sports", "entertainment"}
    assert all(
        article.body.startswith(("Sports One", "Entertainment One"))
        for article in corpus.articles
    )
    assert all(article.news_date == date(2026, 12, 29) for article in corpus.articles)


def test_newsonair_importer_rejects_date_mismatch() -> None:
    importer = NewsonairImporter(
        fetch_html=lambda _: DETAIL.format(title="Wrong date").replace(
            "2026-12-29T09:00:00+00:00", "2026-12-28T09:00:00+00:00"
        )
    )

    with pytest.raises(NewsOnAirFetchError, match="publication date mismatch"):
        importer.fetch_article(
            "https://newsonair.gov.in/wrong-date/",
            expected_date=date(2026, 12, 29),
            topic="sports",
        )


def test_newsonair_void_tags_do_not_break_archive_or_article_depth() -> None:
    archive = """
    <div id="post-1"><img src="x"><br><meta charset="utf-8">
      <h2><a href="/void-sports/">Void Sports</a></h2>
      <time datetime="2026-12-29T09:00:00+00:00"></time><hr><input>
    </div>
    """
    detail = """
    <article><meta charset="utf-8"><h1>Void Sports</h1>
      <time datetime="2026-12-29T09:00:00+00:00"></time><link rel="stylesheet">
      <div class="entry-content"><p>Full article text survives<br>void tags.</p></div>
    </article>
    """
    importer = NewsonairImporter(
        fetch_html={
            "https://newsonair.gov.in/category/sports/": archive,
            "https://newsonair.gov.in/category/sports/page/2/": "",
            "https://newsonair.gov.in/void-sports/": detail,
        }.__getitem__
    )

    corpus = importer.fetch_corpus(date(2026, 12, 29), topics=("sports",))

    assert len(corpus.articles) == 1
    assert corpus.articles[0].title == "Void Sports"
    assert "Full article text survives" in corpus.articles[0].body
