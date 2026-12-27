"""Embed PDF chunks and find the ones closest to a question.

Usage: python embed.py notes.pdf "your question"
"""
import sys

from sentence_transformers import SentenceTransformer

from ingest import ingest

# Multilingual (includes Kannada and Nepali).
# E5 models expect "passage: " and "query: " prefixes.
model = SentenceTransformer("intfloat/multilingual-e5-small")


def embed_chunks(chunks):
    texts = [f"passage: {c['text']}" for c in chunks]
    return model.encode(texts, normalize_embeddings=True)


def search(question, chunks, vectors, top_k=3):
    """Return the top_k (score, chunk) pairs for a question."""
    query = model.encode(f"query: {question}", normalize_embeddings=True)
    scores = vectors @ query  # cosine similarity, as both are normalised
    best = scores.argsort()[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in best]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('Usage: python embed.py notes.pdf "your question"')
    chunks = ingest(sys.argv[1])
    if not chunks:
        sys.exit("No text found in the PDF.")
    for score, chunk in search(sys.argv[2], chunks, embed_chunks(chunks)):
        print(f"--- page {chunk['page']} (score {score:.2f}) ---")
        print(chunk["text"][:300], "\n")
