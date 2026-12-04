import logging
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pro.semantic import SemanticSearch
from pro.hybrid import CombinedSearch
from chat import MODEL_ID, generate_warnings, load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
BM25_PATH = BASE_DIR / "data" / "bm25.pkl"
TOP_N = 3

hybrid_search: CombinedSearch | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load retrieval indexes and the local LLM once at startup."""
    global hybrid_search

    logger.info("Loading BM25 index from %s ...", BM25_PATH)
    with open(BM25_PATH, "rb") as f:
        keyword_search = pickle.load(f)

    logger.info("Loading local vector store ...")
    semantic_search = SemanticSearch()

    hybrid_search = CombinedSearch(keyword_search=keyword_search, vector_search=semantic_search)

    logger.info("Loading local LLM: %s ...", MODEL_ID)
    load_model()

    logger.info("Pipeline ready; server is live. All data stays on this machine.")
    yield

    hybrid_search = None


app = FastAPI(
    title="Pre-Task Safety Warning (OSHA)",
    description="POST /warn: planned work in, 3 similar past accidents with record IDs, "
                "quotes and controls out. Runs fully on this machine.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to the site's front-end origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class WarnRequest(BaseModel):
    """Request body: {"query": "Shuttering for a bridge pier at 8 m height with a crane nearby"}"""
    query: str = ""


class IncidentWarning(BaseModel):
    summary_nr: str
    degree_of_injury: str
    retrieval_score: float
    narrative: str                   # full retrieved record text
    what_happened: str | None = None
    control: str | None = None       # only present if its quote was verified
    control_basis: str | None = None  # "stated" (record says it) or "inferred" (standard fix)
    quote: str | None = None         # exact phrase from the narrative
    grounded: bool = False


class WarnResponse(BaseModel):
    query: str
    warnings: list[IncidentWarning] = []
    message: str = ""


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Pre-task warning API is running. See /docs"}


@app.get("/health", tags=["Utility"])
async def health_check():
    return {"status": "ok" if hybrid_search is not None else "loading"}


@app.post("/warn", response_model=WarnResponse, tags=["RAG"])
def warn(request: WarnRequest):
    query = request.query.strip()
    if not query:
        return WarnResponse(query=query, message="Please describe the planned work.")
    if hybrid_search is None:
        return WarnResponse(query=query, message="Search service is not ready.")

    try:
        results = hybrid_search.search(query, top_n=TOP_N)
        incidents = [
            {
                "summary_nr": str(item["metadata"].get("summary_nr", "")),
                "degree_of_injury": item["metadata"].get("degree_of_injury", ""),
                "text": item["text"],
                "score": float(score),
            }
            for score, item in results
        ]
        if not incidents:
            return WarnResponse(query=query, message="No similar accidents found.")

        return WarnResponse(query=query, warnings=generate_warnings(query, incidents))

    except Exception:
        logger.exception("Error processing query: %s", query)
        return WarnResponse(query=query, message="Sorry, something went wrong.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)