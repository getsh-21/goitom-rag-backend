"""
cleaner.py
============================================================
Parses raw HTML into clean, section-by-section plain text.

WHY THIS STAGE EXISTS SEPARATELY:
Raw HTML is full of tags, icon classes, and navigation clutter
that would pollute the embeddings (an embedding of '<i class=
"fas fa-brain"></i>' is meaningless noise). We use BeautifulSoup
to target your ACTUAL <section id="..."> elements and pull out
just the human-readable text, section by section, so each piece
of the knowledge base is clearly labeled by topic.
============================================================
"""

from bs4 import BeautifulSoup

# Maps each <section id="..."> in your real index.html to a
# human-friendly label used later in metadata and citations.
SECTION_IDS = {
    "hero": "Introduction",
    "about": "About",
    "skills": "Skills",
    "experience": "Experience",
    "projects": "Projects",
    "education": "Education & Certifications",
    "achievements": "Achievements",
    "contact": "Contact",
}


def clean_portfolio_html(html: str) -> dict[str, str]:
    """
    Takes raw HTML, returns a dict like:
        {"About": "I'm an IT student and Founder of Gemed Solutions...",
         "Skills": "React.js JavaScript (ES6+) HTML5 CSS3 ...",
         ...}

    get_text(separator=" ", strip=True) walks all nested tags
    inside a section (headings, paragraphs, spans, list items)
    and joins their text with spaces — so nested elements like
    <span class="skill-tag">React.js</span> are captured
    automatically without needing tag-specific logic.
    """
    soup = BeautifulSoup(html, "html.parser")
    sections_text: dict[str, str] = {}

    for section_id, label in SECTION_IDS.items():
        section_tag = soup.find(id=section_id)
        if section_tag is None:
            # Section missing from the page — skip it rather than
            # crashing, so ingestion survives minor site restructuring.
            continue

        text = section_tag.get_text(separator=" ", strip=True)

        # Collapse repeated whitespace that get_text sometimes leaves
        text = " ".join(text.split())

        sections_text[label] = text

    return sections_text


if __name__ == "__main__":
    # Test this stage independently, chained onto the scraper.
    from scraper import fetch_portfolio_html

    html = fetch_portfolio_html()
    sections = clean_portfolio_html(html)

    for label, text in sections.items():
        print(f"\n=== {label} ({len(text)} chars) ===")
        print(text[:200], "...")