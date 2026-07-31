import sys

from ai_trends_rag.bm25 import BM25Retriever
from ai_trends_rag.chunking import chunk_documents, get_chunker
from ai_trends_rag.dense import TfidfDenseRetriever
from ai_trends_rag.url_loader import load_documents


chunker_name = sys.argv[1] if len(sys.argv) > 1 else "sentence"
query = "How do agents use memory and tools?"

docs = load_documents(refresh=False)
chunker = get_chunker(chunker_name)
chunks = chunk_documents(docs, chunker)

bm25 = BM25Retriever(chunks)
dense = TfidfDenseRetriever(chunks)

print(f"chunker: {chunker_name}")
print(f"documents: {len(docs)}")
print(f"chunks: {len(chunks)}")
print(f"query: {query}")

print("\nBM25 RESULTS")
for chunk, score in bm25.search(query, top_k=3):
    print()
    print(f"{chunk.id} | score={score:.2f}")
    print(chunk.title)
    print(chunk.text[:300])

print("\nDENSE RESULTS")
for chunk, score in dense.search(query, top_k=3):
    print()
    print(f"{chunk.id} | score={score:.3f}")
    print(chunk.title)
    print(chunk.text[:300])