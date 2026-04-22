"""
KGQA Movie System — FastAPI Server
Provides REST API endpoints for question answering and knowledge graph visualization.
"""

import json
import os
import logging
import pathlib
import warnings
from contextlib import asynccontextmanager

# Suppress harmless "Can't initialize NVML" warning on CPU-only machines
warnings.filterwarnings("ignore", message="Can't initialize NVML", category=UserWarning)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global knowledge graph instance
kg = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: pre-load and cache ALL models for zero cold-start latency."""
    global kg
    logger.info("Starting KGQA Movie System...")

    # 1. N-gram classifier
    try:
        from pipeline.classifier import _ensure_model_trained
        _ensure_model_trained()
        logger.info("N-gram classifier cached (13 classes)")
    except Exception as e:
        logger.error(f"Classifier load failed: {e}")

    # 2. NLTK data
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except Exception:
        pass

    # 3. spaCy model (used by preprocessor)
    try:
        import spacy
        spacy.load("en_core_web_sm")
        logger.info("spaCy model cached (en_core_web_sm)")
    except Exception as e:
        logger.error(f"spaCy load failed: {e}")

    # 4. Sentence-BERT model + relation embeddings
    try:
        from pipeline.semantic_extractor import _get_sbert, _get_relation_embeddings
        _get_sbert()
        _get_relation_embeddings()
        logger.info("Sentence-BERT cached (all-MiniLM-L6-v2 + 12 relation embeddings)")
    except Exception as e:
        logger.error(f"SBERT load failed: {e}")

    # 5. Vertex AI Gemini client
    try:
        from pipeline.llm_fallback import _init_client
        client = _init_client()
        if client:
            logger.info("Vertex AI Gemini client cached")
        else:
            logger.warning("Vertex AI not configured — LLM fallback disabled")
    except Exception as e:
        logger.error(f"Gemini init failed: {e}")

    # 6. Relation map
    try:
        from pipeline.semantic_parser import _load_relation_map
        rmap = _load_relation_map()
        logger.info(f"Relation map cached ({len(rmap)} phrases)")
    except Exception as e:
        logger.error(f"Relation map load failed: {e}")

    # 7. Knowledge graph
    from knowledge_graph import KnowledgeGraphStore
    kg = KnowledgeGraphStore()
    logger.info(f"Knowledge graph ready: {kg.get_full_graph()['stats']}")

    logger.info("All models cached — server ready for requests.")
    yield
    logger.info("Shutting down KGQA Movie System.")


app = FastAPI(
    title="KGQA Movie System",
    description="Domain-Specific Knowledge Graph Question Answering System for the Movie Domain using Wikidata",
    version="1.0",
    lifespan=lifespan,
)

# CORS — allow frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
async def ask(req: QuestionRequest):
    """Answer a natural language question about movies using Wikidata."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    from pipeline import answer_question
    result = answer_question(req.question)

    # Grow the knowledge graph with this query's results
    if kg is not None:
        kg.add_from_result(result)

    return result


@app.get("/graph-data")
async def graph_data():
    """Return the full persistent knowledge graph for visualization."""
    if kg is None:
        return {"nodes": [], "edges": [], "last_traversal": [], "stats": {}}
    return kg.get_full_graph()


@app.get("/health")
async def health():
    """Health check endpoint."""
    stats = kg.get_full_graph()["stats"] if kg else {}
    return {"status": "ok", "graph": stats}


# --- Serve frontend static files (must be LAST) ---
FRONTEND_DIR = pathlib.Path(__file__).parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
