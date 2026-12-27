"""PDF -> text -> overlapping chunks, keeping page numbers.

Usage: python ingest.py notes.pdf
"""
import sys

from pypdf import PdfReader

CHUNK_WORDS = 200
OVERLAP_WORDS = 40


def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into word chunks that overlap slightly."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def ingest(path):
    """Return a list of {"page": n, "text": "..."} for a PDF."""
    reader = PdfReader(path)
    results = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for chunk in chunk_text(text):
            results.append({"page": number, "text": chunk})
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python ingest.py notes.pdf")
    chunks = ingest(sys.argv[1])
    if not chunks:
        sys.exit("No text found. The PDF may be scanned images.")
    print(f"{len(chunks)} chunks\n")
    for c in chunks[:3]:
        print(f"--- page {c['page']} ---\n{c['text']}\n")
