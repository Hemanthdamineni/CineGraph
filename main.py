"""
KGQA Movie System — FastAPI Server
Provides REST API endpoints for question answering and evaluation.
"""

import json
import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: ensure classifier model is trained."""
    logger.info("Starting KGQA Movie System...")
    try:
        from pipeline.classifier import _ensure_model_trained
        _ensure_model_trained()
        logger.info("N-gram classifier model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load classifier model: {e}")

    # Download NLTK data if needed
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except Exception:
        pass

    yield
    logger.info("Shutting down KGQA Movie System.")


app = FastAPI(
    title="KGQA Movie System",
    description="Domain-Specific Knowledge Graph Question Answering System for the Movie Domain using Wikidata",
    version="1.0",
    lifespan=lifespan,
)


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    question: str
    answer: str
    question_type: str
    sparql_query: Optional[str] = None
    confidence: float
    primary_entity: dict


@app.post("/ask", response_model=QuestionResponse)
async def ask(req: QuestionRequest):
    """Answer a natural language question about movies using Wikidata."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    from pipeline import answer_question
    result = answer_question(req.question)
    return result


@app.get("/evaluate")
async def run_evaluation():
    """Run the full evaluation suite against the ground-truth dataset."""
    from pipeline.evaluator import evaluate_system, load_eval_dataset
    from pipeline import answer_question

    dataset = load_eval_dataset()
    if not dataset:
        raise HTTPException(status_code=500, detail="Could not load evaluation dataset")

    metrics = evaluate_system(dataset, lambda q: answer_question(q)["answer"])
    return metrics


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "KGQA Movie System",
        "version": "1.0",
        "endpoints": {
            "/ask": "POST - Answer a question",
            "/evaluate": "GET - Run evaluation",
            "/health": "GET - Health check",
        },
    }
