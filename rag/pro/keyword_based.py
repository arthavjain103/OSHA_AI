import nltk
from rank_bm25 import BM25Okapi

# Recent NLTK versions need "punkt_tab"; older ones need "punkt". Fetch whichever is missing.
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


class KeywordSearchBM25:
    def __init__(self, documents, metadatas=None):
        """
        Initialize the KeywordSearchBM25 class with a list of documents.

        Parameters:
        - documents (list of str): A list of documents to be searched.
        - metadatas (list of dict, optional): Metadata for each document,
          same length/order as `documents`. Defaults to empty dicts so
          metadata always flows alongside text, matching what is stored
          in the local vector store for the same chunk.
        """
        self.documents = documents
        self.metadatas = metadatas if metadatas is not None else [{} for _ in documents]
        self.tokenized_docs = [nltk.word_tokenize(doc.lower()) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def preprocess_query(self, query):
        """Tokenize and lowercase the query."""
        return nltk.word_tokenize(query.lower())

    def search(self, query, top_n=5):
        """
        Perform a keyword-based search using BM25 and return the top N results.

        Returns:
        - list of tuple: (score, document text, metadata dict) for the top N results.
        """
        tokenized_query = self.preprocess_query(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(scores, self.documents, self.metadatas),
            key=lambda x: x[0],
            reverse=True,
        )[:top_n]
        return [(score, doc, meta) for score, doc, meta in ranked]