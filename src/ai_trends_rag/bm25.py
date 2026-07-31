import re

from rank_bm25 import BM25Okapi

from ai_trends_rag.schema import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.tokenized_chunks = [tokenize(chunk.text) for chunk in chunks]
        self.index = BM25Okapi(self.tokenized_chunks)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        tokenized_query = tokenize(query)
        scores = self.index.get_scores(tokenized_query)

        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        return ranked[:top_k]