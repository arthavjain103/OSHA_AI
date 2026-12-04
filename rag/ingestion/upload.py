import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"
BATCH_SIZE = 64

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VECTOR_PATH = DATA_DIR / "vectors.npy"
META_PATH = DATA_DIR / "vector_meta.json"

# e5 models expect these prefixes: "passage: " for documents, "query: " for queries.
PASSAGE_PREFIX = "passage: "


def chunk_id(chunk):
    """Unique per chunk: a long incident split in parts keeps one summary_nr."""
    return f"{chunk.metadata['summary_nr']}_{chunk.metadata.get('chunk_index', 0)}"


def upload(chunks):

    if not chunks:
        print("No chunks to upload.")
        return

    model = SentenceTransformer(MODEL_NAME)

    # Validate IDs and the embedding model's token limit before spending time encoding.
    seen_ids = set()
    for chunk in chunks:
        cid = chunk_id(chunk)
        if cid in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {cid}")
        seen_ids.add(cid)

        n_tokens = len(
            model.tokenizer(
                PASSAGE_PREFIX + chunk.page_content,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        )
        if n_tokens > model.max_seq_length:
            raise ValueError(
                f"Chunk {cid} has {n_tokens} tokens, over the model limit "
                f"of {model.max_seq_length}. Split long narratives in chunker.py."
            )
    print("Token validation successful.")

    texts = [PASSAGE_PREFIX + c.page_content for c in chunks]
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    records = [
        {"id": chunk_id(c), "text": c.page_content, "metadata": c.metadata}
        for c in chunks
    ]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VECTOR_PATH, vectors)
    META_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    print(f"Saved {len(records)} vectors {vectors.shape} to {VECTOR_PATH}")
    print(f"Saved metadata to {META_PATH}")