"""
scraper.py
============================================================
Fetches the raw HTML of the live portfolio site.

WHY WE SCRAPE THE LIVE SITE INSTEAD OF READING LOCAL FILES:
This guarantees the knowledge base always reflects exactly
what's actually deployed and visible to visitors — not a
possibly-stale local copy. Re-running this after updating the
portfolio automatically picks up new content.
============================================================
"""

import requests

PORTFOLIO_URL = "https://goitom-portfolio.netlify.app/"


def fetch_portfolio_html(url: str = PORTFOLIO_URL) -> str:
    """
    Downloads the raw HTML of the portfolio homepage.
    Raises an exception if the site is unreachable — we want
    ingestion to fail loudly here rather than silently building
    an empty knowledge base.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    return response.text


if __name__ == "__main__":
    html = fetch_portfolio_html()
    print(f"Fetched {len(html)} characters of HTML from {PORTFOLIO_URL}")
    print(html[:300], "...")