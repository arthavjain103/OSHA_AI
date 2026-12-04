from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

MODEL_NAME = "intfloat/multilingual-e5-base"
MAX_CHUNK_TOKENS = 450  # 512 limit safe margin for e5-base, 768 for e5-large, 1024 for e5-small
CHUNK_OVERLAP_TOKENS = 50

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

long_record_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer,
    chunk_size=MAX_CHUNK_TOKENS,
    chunk_overlap=CHUNK_OVERLAP_TOKENS,
    separators=[". ", " ", ""],
)


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Keep normal OSHA narratives as 1 incident = 1 chunk,
    and split only rare long narratives (> 450 tokens) at sentence boundaries.
    """
    chunks = []

    for doc in documents:
        text = doc.page_content.strip()
        if not text:
            continue

        # ~1200 chars is always well under 450 tokens; only tokenize longer texts
        if len(text) <= 1200:
            parts = [text]
        else:
            parts = long_record_splitter.split_text(text)

        summary_nr = str(doc.metadata["summary_nr"])

        for i, part in enumerate(parts):
            metadata = doc.metadata.copy()
            metadata.update(
                {
                    "chunk_index": i,
                    "n_chunks": len(parts),
                    "chunk_id": f"{summary_nr}_{i}",
                }
            )
            chunks.append(Document(page_content=part, metadata=metadata))

    n_split = len({c.metadata["summary_nr"] for c in chunks if c.metadata["n_chunks"] > 1})
    print(f"Total Chunks Created: {len(chunks)} ({n_split} long incidents split)")
    return chunks