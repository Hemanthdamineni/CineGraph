# CineGraph — AI-Powered Cinematic Knowledge Platform

A production-grade, hybrid neural-symbolic question answering system for movies. CineGraph combines semantic NLP extraction, a knowledge graph backed by Wikidata, and Vertex AI Gemini fallback to answer natural language questions about the cinematic universe.

**Course:** Natural Language Processing (CSE 423), SRM University–AP  
**Stack:** Python 3.13, FastAPI, spaCy, Sentence-BERT, Vertex AI Gemini, Wikidata SPARQL  
**Frontend:** Tailwind CSS, D3.js (Force-directed graph), vanilla JS

---

## Architecture

### Tiered Intelligence Pipeline

The system uses a **3-tier extraction strategy** for maximum accuracy:

| Tier | Component | Role |
|------|-----------|------|
| **Primary** | spaCy Dependency Tree + SBERT | Syntax parsing + semantic similarity (12 relation embeddings) |
| **Secondary** | Vertex AI Gemini (`gemini-3.1-flash-lite-preview`) | LLM fallback for low-confidence extractions (< 0.6) |
| **Tertiary** | Regex patterns | Strict last-resort for edge cases |

### Full Pipeline Flow

```
Question (string)
  → [1] Preprocessor         — spaCy tokenization, POS, NER, dependency parse
  → [2] Classifier           — N-gram LM with Laplace smoothing → 1 of 13 question types
  → [3] Semantic Extractor   — SBERT cosine similarity + spaCy dep-tree extraction
  → [4] Semantic Parser      — Extract SemanticFrame (intent, entity, relation, constraints)
  → [5] Entity Linker        — Map entity text → Wikidata QID via API
  → [6] Query Builder        — SemanticFrame + QIDs → SPARQL query string
  → [7] Graph Executor       — Execute SPARQL on Wikidata endpoint
  → [8] NLG                  — Template-based answer string generation
  → [9] LLM Fallback         — Vertex AI Gemini for low-confidence classification/extraction
  → [10] Evaluator           — Metrics computation (separate, not in live path)
```

### Startup Optimization

All heavy models are **pre-loaded and cached at server boot** (zero cold-start latency):

- N-gram classifier (13 classes)
- spaCy model (`en_core_web_sm`)
- Sentence-BERT (`all-MiniLM-L6-v2` on CUDA if available)
- SBERT relation embeddings (12 pre-computed vectors)
- Vertex AI Gemini client
- Relation map + Knowledge graph store

---

## Quick Start

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (optional, for SBERT acceleration)
- Google Cloud API key (for Vertex AI Gemini fallback)

### 1. Install Dependencies

```bash
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### 2. Configure Environment

Create a `.env` file in the `backend/` directory:

```env
SPARQL_ENDPOINT=https://query.wikidata.org/sparql
SPARQL_USER_AGENT=KGQAMovieBot/1.0 (student project; contact@example.com)
WIKIDATA_ENTITY_SEARCH=https://www.wikidata.org/w/api.php
SPARQL_TIMEOUT=30
LOG_LEVEL=INFO
GOOGLE_CLOUD_API_KEY=<your-google-cloud-api-key>
MODEL_ID=gemini-3.1-flash-lite-preview
```

### 3. Start the Server

```bash
cd backend
python -m uvicorn main:app --reload
```

The server starts on `http://localhost:8000` and serves both the API and the frontend.

### 4. Open the Frontend

Navigate to `http://localhost:8000/index.html` in your browser.

---

## Frontend Pages

| Page | URL | Description |
|------|-----|-------------|
| **Landing** | `/index.html` | Cinematic hero, feature grid, graph preview |
| **Intelligence** | `/ask.html` | Query input with live pipeline visualization |
| **Knowledge Graph** | `/graph.html` | Interactive D3.js force-directed graph |
| **History** | `/history.html` | Query history with re-run capability |
| **Pipeline** | `/explainability.html` | Pipeline trace & explainability view |

---

## Supported Question Types (13)

| Type | Example |
|------|---------|
| DIRECTOR | "Who directed Inception?" |
| CAST | "Who starred in The Dark Knight?" |
| GENRE | "What genre is Parasite?" |
| RELEASE_YEAR | "When did Interstellar come out?" |
| PLOT | "What is Inception about?" |
| AWARD | "Did La La Land win any Oscars?" |
| BOX_OFFICE | "How much did Avengers earn?" |
| RATING | "What is the IMDb rating of Interstellar?" |
| RUNTIME | "How long is The Dark Knight?" |
| LANGUAGE | "What language is Parasite in?" |
| COUNTRY | "Where was Inception produced?" |
| PRODUCER | "Who produced The Godfather?" |
| MULTI_HOP | "What movies did Christopher Nolan direct?" |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/ask` | Answer a natural language question |
| `GET` | `/graph` | Get full knowledge graph (nodes + edges) |
| `GET` | `/evaluate` | Run evaluation against ground truth |
| `GET` | `/health` | Health check with pipeline status |
| `GET` | `/` | API information |

### Example Request

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who directed Inception?"}'
```

### Example Response

```json
{
  "question": "Who directed Inception?",
  "answer": "Inception was directed by Christopher Nolan.",
  "sparql": "SELECT ?directorLabel WHERE { ... }",
  "entity_id": "Q25188",
  "question_type": "DIRECTOR",
  "confidence": 0.94,
  "pipeline_trace": {
    "classifier_method": "ngram",
    "extraction_method": "sbert_semantic",
    "fallback_used": false
  }
}
```

---

## Dependencies

```
# Core API
fastapi, uvicorn, pydantic, python-dotenv, httpx

# NLP & Preprocessing
spacy (en_core_web_sm), nltk

# Semantic Extraction
sentence-transformers (all-MiniLM-L6-v2), transformers, torch

# Vertex AI LLM Fallback
google-genai (vertexai=True)

# Knowledge Graph & SPARQL
SPARQLWrapper, requests

# ML & Data
scikit-learn, numpy, pandas
```

---

## Project Structure

```
CineGraph/
├── backend/
│   ├── main.py                    # FastAPI server + startup caching
│   ├── knowledge_graph.py         # In-memory KG store
│   ├── requirements.txt           # Python dependencies
│   ├── .env                       # Environment config
│   ├── pipeline/
│   │   ├── __init__.py            # answer_question() orchestrator
│   │   ├── preprocessor.py        # spaCy tokenization, POS, NER, dep parse
│   │   ├── classifier.py          # N-gram classifier (13 types)
│   │   ├── semantic_parser.py     # SemanticFrame extraction (regex + rules)
│   │   ├── semantic_extractor.py  # SBERT + spaCy dep-tree semantic extraction
│   │   ├── llm_fallback.py        # Vertex AI Gemini client (vertexai=True)
│   │   ├── entity_linker.py       # Wikidata QID resolution
│   │   ├── query_builder.py       # SPARQL query construction
│   │   ├── graph_executor.py      # SPARQL execution engine
│   │   ├── nlg.py                 # Template-based NL answer generation
│   │   └── evaluator.py           # Evaluation metrics
│   ├── data/
│   │   ├── question_types.json    # Training corpus (370+ questions, 13 types)
│   │   ├── relation_map.json      # NL phrases → Wikidata properties
│   │   ├── templates.json         # NLG answer templates
│   │   ├── eval_dataset.json      # Ground-truth QA pairs
│   │   └── ngram_model/           # Saved classifier model
│   └── tests/
│       ├── test_preprocessor.py
│       ├── test_classifier.py
│       ├── test_entity_linker.py
│       ├── test_query_builder.py
│       └── test_end_to_end.py
├── frontend/
│   ├── index.html                 # Landing page (cinematic hero + features)
│   ├── ask.html                   # Query interface with pipeline steps
│   ├── graph.html                 # D3.js force-directed knowledge graph
│   ├── history.html               # Query history log
│   ├── explainability.html        # Pipeline trace visualization
│   └── app.js                     # Shared API client & utilities
└── README.md
```

---

## Design Decisions

- **Eager Caching:** All heavy models (spaCy, SBERT, Gemini client, KG) load at server startup — zero latency on first query.
- **Vertex AI Only:** The system uses `google-genai` SDK with `vertexai=True` exclusively. No dual-mode fallback.
- **SBERT Semantic Matching:** Uses cosine similarity against 12 pre-computed relation embeddings for high-precision relation extraction.
- **Confidence Gating:** N-gram classifier results below 0.6 confidence trigger the Vertex AI Gemini LLM for reclassification.
- **Frontend Served by Backend:** FastAPI's `StaticFiles` serves the frontend directly — no separate web server needed.

---

## License

Academic project — SRM University–AP, 2026.
