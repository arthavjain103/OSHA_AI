import pickle
from pathlib import Path

from ingestion.csv_loader import load_documents
from ingestion.chunker import chunk_documents
from ingestion.upload import upload
from pro.keyword_based import KeywordSearchBM25

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "osha_rag_data.csv"
BM25_PATH = BASE_DIR / "data" / "bm25.pkl"


def run_ingestion():
    # 1. Load CSV
    docs = load_documents(CSV_PATH)

    # 2. Create chunks
    chunks = chunk_documents(docs)

    # 3. Upload / save embeddings
    upload(chunks)

    # 4. Extract clean text for BM25
    chunk_texts = [chunk.page_content for chunk in chunks]
    chunk_metadatas = [chunk.metadata for chunk in chunks]

    # 5. Build BM25 index
    keyword_search = KeywordSearchBM25(
        chunk_texts,
        metadatas=chunk_metadatas,
    )

    # 6. Save BM25 model
    BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(keyword_search, f)

    print("\nIngestion completed successfully!")
    print(f"Total documents: {len(docs)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"BM25 saved at: {BM25_PATH}")


if __name__ == "__main__":
    run_ingestion()