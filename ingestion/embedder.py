import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv
from ingestion.parser import parse_filing
from ingestion.downloader import download_filing
from config import COMPANIES, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL

load_dotenv()

VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "..", "vectorstore")

openai_client = OpenAI(api_key=os.getenv("api_key"))
chroma_client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
collection = chroma_client.get_or_create_collection("sec_filings")


def _chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i: i + CHUNK_SIZE])
        chunks.append(chunk)
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _embed(texts: list[str]) -> list[list[float]]:
    response = openai_client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def get_stored_tickers() -> set[str]:
    results = collection.get(include=["metadatas"])
    return {m["ticker"] for m in results["metadatas"]} if results["metadatas"] else set()


def embed_and_store(ticker: str) -> None:
    print(f"Processing {ticker}...")
    filing = parse_filing(ticker)

    for section_name in ["item_1a", "item_7"]:
        text = filing[section_name]
        if not text:
            print(f"  {section_name}: no content found, skipping")
            continue

        chunks = _chunk_text(text)
        embeddings = []
        for i in range(0, len(chunks), 100):
            embeddings.extend(_embed(chunks[i: i + 100]))

        ids = [f"{ticker}_{section_name}_{i}" for i in range(len(chunks))]
        existing = collection.get(ids=ids)["ids"]
        if existing:
            collection.delete(ids=existing)

        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"ticker": ticker, "section": section_name} for _ in chunks],
            ids=ids,
        )
        print(f"  {section_name}: stored {len(chunks)} chunks")


def sync(on_progress=None) -> None:
    stored = get_stored_tickers()
    missing = [t for t in COMPANIES if t not in stored]

    if not missing:
        if on_progress:
            on_progress("Vector store is up to date.")
        return

    for ticker in missing:
        if on_progress:
            on_progress(f"Downloading and embedding {ticker}...")
        download_filing(ticker)
        embed_and_store(ticker)

    if on_progress:
        on_progress("Done.")


def embed_all() -> None:
    for ticker in COMPANIES:
        embed_and_store(ticker)
    print("\nDone. All filings embedded and stored in ChromaDB.")


if __name__ == "__main__":
    embed_all()
