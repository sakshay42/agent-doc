from dataclasses import dataclass, field


@dataclass
class Source:
    id: str
    title: str
    org: str
    url: str
    topics: list[str] = field(default_factory=list)


@dataclass
class Document:
    source: Source
    text: str


@dataclass
class Chunk:
    id: str
    source_id: str
    title: str
    url: str
    text: str
    chunk_index: int