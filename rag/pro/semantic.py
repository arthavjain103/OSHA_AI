import json

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from ingestion.upload import META_PATH, MODEL_NAME, VECTOR_PATH


class SemanticSearch:
    """
    Semantic (vector) search over locally stored embeddings.
    """

    def __init__(self):
        if not VECTOR_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError("Vector store not found. Run ingest.py first.")

        self.embedding_model = SentenceTransformer(MODEL_NAME)
        self.vectors = np.load(VECTOR_PATH)
        self.records = json.loads(META_PATH.read_text(encoding="utf-8"))

        if len(self.records) != len(self.vectors):
            raise ValueError("Vectors and metadata are out of sync; re-run ingest.py.")

    def search(self, query, top_n=5):
      
        query_vec = self.embedding_model.encode(
            f"query: {query}", normalize_embeddings=True
        ).astype(np.float32)

        scores = self.vectors @ query_vec
        top = np.argsort(-scores)[:top_n]

        return [
            (
                Document(
                    page_content=self.records[i]["text"],
                    metadata=self.records[i]["metadata"],
                ),
                float(scores[i]),
            )
            for i in top
        ]