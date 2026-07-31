from pathlib import Path

import requests
import trafilatura
import yaml

from ai_trends_rag.schema import Document, Source


def load_sources(path: str = "data/sources.yaml") -> list[Source]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return [
        Source(
            id=item["id"],
            title=item["title"],
            org=item["org"],
            url=item["url"],
            topics=item.get("topics", []),
        )
        for item in data["sources"]
    ]


def fetch_url(url: str) -> str:
    response = requests.get(
        url,
        timeout=20,
        headers={"User-Agent": "ai-trends-rag-assistant/0.1"},
    )
    response.raise_for_status()
    return response.text


def extract_text(html: str) -> str:
    text = trafilatura.extract(html)

    if not text:
        raise ValueError("Could not extract readable text from page")

    return text.strip()


def cache_path(source: Source, cache_dir: str = "data/cache") -> Path:
    return Path(cache_dir) / f"{source.id}.txt"


def load_document(source: Source, refresh: bool = False) -> Document:
    path = cache_path(source)

    if path.exists() and not refresh:
        text = path.read_text(encoding="utf-8")
        return Document(source=source, text=text)

    html = fetch_url(source.url)
    text = extract_text(html)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    return Document(source=source, text=text)


def load_documents(refresh: bool = False) -> list[Document]:
    sources = load_sources()
    return [load_document(source, refresh=refresh) for source in sources]