import os
import sqlite3
from pathlib import Path
import requests
from dotenv import load_dotenv

# Load environment variables from project root .env if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_DB_PATH = PROJECT_ROOT / "news_archive.db"
GNEWS_SEARCH_URL = "https://gnews.io/api/v4/search"


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the SQLite articles table if it does not already exist."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                source TEXT,
                published_at TEXT,
                url TEXT UNIQUE,
                summary TEXT,
                fetched_query TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def fetch_gnews(query: str, max_results: int = 5, lang: str = "en") -> list[dict]:
    """Fetch recent news articles from GNews for a search query."""
    api_key = os.getenv("GNEWS_API_KEY", "").strip()
    if not api_key or api_key == "your_gnews_api_key_here":
        raise ValueError(
            "GNEWS_API_KEY is missing or still set to the placeholder. "
            "Add your real key to the .env file in the project root."
        )

    response = requests.get(
        GNEWS_SEARCH_URL,
        params={
            "q": query,
            "max": max_results,
            "lang": lang,
            "apikey": api_key,
        },
        timeout=15,
    )
    response.raise_for_status()

    payload = response.json()
    articles = []
    for art in payload.get("articles", []):
        articles.append(
            {
                "title": art.get("title") or "",
                "source": (art.get("source") or {}).get("name") or "",
                "published_at": art.get("publishedAt") or "",
                "url": art.get("url") or "",
                "summary": art.get("description") or art.get("content") or "",
            }
        )
    return articles


def save_articles(
    articles: list[dict],
    query: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert new articles into SQLite, skipping duplicate URLs."""
    init_db(db_path)
    inserted_count = 0
    with sqlite3.connect(db_path) as conn:
        for art in articles:
            if not art.get("url"):
                continue
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO articles
                    (title, source, published_at, url, summary, fetched_query)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    art.get("title", ""),
                    art.get("source", ""),
                    art.get("published_at", ""),
                    art["url"],
                    art.get("summary", ""),
                    query,
                ),
            )
            if cursor.rowcount > 0:
                inserted_count += 1
    return inserted_count


def search_archive(
    query: str,
    limit: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Search past and newly saved articles in the local SQLite archive."""
    init_db(db_path)
    pattern = f"%{query}%"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT title, source, published_at, url, summary, fetched_query
            FROM articles
            WHERE title LIKE ? OR summary LIKE ? OR fetched_query LIKE ?
            ORDER BY published_at DESC, id DESC
            LIMIT ?
            """,
            (pattern, pattern, pattern, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_and_search(
    query: str,
    max_results: int = 5,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict:
    """Fetch live articles, store them in SQLite, and return combined archive matches."""
    fresh = fetch_gnews(query=query, max_results=max_results)
    newly_saved = save_articles(fresh, query=query, db_path=db_path)
    matches = search_archive(query=query, limit=10, db_path=db_path)
    return {
        "fetched_count": len(fresh),
        "newly_saved": newly_saved,
        "archive_matches": matches,
    }


if __name__ == "__main__":
    sample_query = "science"
    result = fetch_and_search(sample_query, max_results=3)
    print(
        f"Fetched: {result['fetched_count']} | "
        f"Newly saved to SQLite: {result['newly_saved']} | "
        f"Archive matches: {len(result['archive_matches'])}"
    )
    for item in result["archive_matches"]:
        print(f"- [{item['published_at']}] ({item['source']}) {item['title']}")
        print(f"  {item['url']}")