from abc import ABC, abstractmethod
import re

from ai_trends_rag.schema import Chunk, Document


class Chunker(ABC):
    @abstractmethod
    def split(self, text: str) -> list[str]:
        pass


class FixedWordChunker(Chunker):
    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        words = text.split()

        if self.chunk_size <= self.overlap:
            raise ValueError("chunk_size must be greater than overlap")

        chunks = []
        start = 0

        while start < len(words):
            end = start + self.chunk_size
            chunks.append(" ".join(words[start:end]))

            if end >= len(words):
                break

            start = end - self.overlap

        return chunks


class SentenceChunker(Chunker):
    def __init__(self, max_words: int = 800, overlap_sentences: int = 2):
        self.max_words = max_words
        self.overlap_sentences = overlap_sentences

    def split(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())

        chunks = []
        current = []

        for sentence in sentences:
            candidate = current + [sentence]

            if len(" ".join(candidate).split()) > self.max_words and current:
                chunks.append(" ".join(current))
                current = current[-self.overlap_sentences:]

            current.append(sentence)

        if current:
            chunks.append(" ".join(current))

        return chunks


class MarkdownSectionChunker(Chunker):
    def __init__(self, max_words: int = 900):
        self.max_words = max_words
        self.fallback = FixedWordChunker(chunk_size=max_words, overlap=150)

    def split(self, text: str) -> list[str]:
        sections = re.split(r"\n(?=#{1,3}\s+)", text)

        chunks = []

        for section in sections:
            section = section.strip()
            if not section:
                continue

            if len(section.split()) <= self.max_words:
                chunks.append(section)
            else:
                chunks.extend(self.fallback.split(section))

        return chunks


def get_chunker(name: str) -> Chunker:
    if name == "fixed":
        return FixedWordChunker()
    if name == "sentence":
        return SentenceChunker()
    if name == "markdown":
        return MarkdownSectionChunker()

    raise ValueError(f"Unknown chunker: {name}")


def chunk_documents(documents: list[Document], chunker: Chunker) -> list[Chunk]:
    chunks = []

    for doc in documents:
        text_chunks = chunker.split(doc.text)

        for index, text in enumerate(text_chunks):
            chunks.append(
                Chunk(
                    id=f"{doc.source.id}:{index}",
                    source_id=doc.source.id,
                    title=doc.source.title,
                    url=doc.source.url,
                    text=text,
                    chunk_index=index,
                )
            )

    return chunks