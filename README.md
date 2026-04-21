# CineGraph: A Domain-Specific Knowledge Graph Question Answering System for Movies

A hybrid neural-symbolic question answering system that answers natural language questions about movies using Wikidata as the knowledge graph.

**Course:** Natural Language Processing (CSE 423), SRM University–AP  
**Stack:** Python 3.11, FastAPI, spaCy, NLTK, Wikidata SPARQL  
**Environment:** [Pixi](https://pixi.sh) (reproducible conda + pypi package management)

## Architecture

The system is a sequential 8-module pipeline:

```
Question (string)
  → [1] Preprocessor      — spaCy tokenization, POS, NER, dep parse
  → [2] Classifier        — N-gram LM with Laplace smoothing → 1 of 8 question types
  → [3] Semantic Parser   — Extract SemanticFrame (intent, entity, relation)
  → [4] Entity Linker     — Map entity text → Wikidata QID via API
  → [5] Query Builder     — SemanticFrame + QIDs → SPARQL query string
  → [6] Graph Executor    — Execute SPARQL on Wikidata endpoint
  → [7] NLG               — Template-based answer string generation
  → [8] Evaluator         — Metrics computation (separate, not in live path)
```

## Quick Start

### Prerequisites

Install [pixi](https://pixi.sh):

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

### 1. Install Dependencies

```bash
# Install all Python dependencies (conda + pypi)
pixi install

# Download spaCy model and NLTK data
pixi run setup
```

### 2. Train the N-gram Classifier

```bash
pixi run train
```

### 3. Quick Pipeline Test

```bash
pixi run smoke-test
```

Expected output:
```
Answer: Inception was directed by Christopher Nolan.
SPARQL: PREFIX wd: <http://www.wikidata.org/entity/> ...
QID: Q25188
Type: DIRECTOR
```

### 4. Run Tests

```bash
# Full test suite (requires internet for Wikidata API)
pixi run test

# Offline tests only (no network required)
pixi run test-offline
```

### 5. Start the Server

```bash
pixi run serve
```

### 6. Test Endpoints

```bash
# Single-hop question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who directed Inception?"}'

# Multi-hop question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What movies did Christopher Nolan direct?"}'

# Genre question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What genre is Parasite?"}'

# Release year
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "When was Interstellar released?"}'

# Award question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Did Parasite win an Oscar?"}'

# Run evaluation
curl http://localhost:8000/evaluate

# Health check
curl http://localhost:8000/health
```

## Pixi Tasks

| Task | Command | Description |
|---|---|---|
| `setup` | `pixi run setup` | Download spaCy model + NLTK data |
| `train` | `pixi run train` | Train N-gram classifier and save model |
| `serve` | `pixi run serve` | Start FastAPI server on port 8000 |
| `test` | `pixi run test` | Run full test suite (71 tests) |
| `test-offline` | `pixi run test-offline` | Run offline tests only (no network) |
| `smoke-test` | `pixi run smoke-test` | Quick pipeline end-to-end check |
| `evaluate` | `pixi run evaluate` | Run full evaluation against ground truth |

## Supported Question Types

| Type | Example |
|---|---|
| DIRECTOR | "Who directed Inception?" |
| CAST | "Who starred in The Dark Knight?" |
| GENRE | "What genre is Parasite?" |
| RELEASE_YEAR | "When did Interstellar come out?" |
| PLOT | "What is Inception about?" |
| AWARD | "Did La La Land win any Oscars?" |
| BOX_OFFICE | "How much did Avengers earn?" |
| MULTI_HOP | "What movies did Christopher Nolan direct?" |

## Multi-hop Queries

The system supports complex multi-step questions:

1. **Movies by director:** "What movies did Christopher Nolan direct?"
2. **Cast of director's movies:** "Who starred in Christopher Nolan's films?"
3. **Movies by actor in a year:** "What movies did Leonardo DiCaprio make in 2010?"
4. **Award-winning movies:** "Which Spielberg movies won Oscars?"

## API Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/ask` | Answer a question |
| GET | `/evaluate` | Run full evaluation |
| GET | `/health` | Health check |
| GET | `/` | API information |

## Project Structure

```
kgqa-movie/
├── pixi.toml               # Pixi workspace config (deps + tasks)
├── pixi.lock                # Locked dependency versions
├── main.py                  # FastAPI server
├── requirements.txt         # Legacy pip requirements (reference)
├── .env                     # Configuration
├── README.md
├── pipeline/
│   ├── __init__.py          # answer_question() orchestrator
│   ├── preprocessor.py      # Module 1: NLP preprocessing
│   ├── classifier.py        # Module 2: N-gram classifier
│   ├── semantic_parser.py   # Module 3: Semantic frame extraction
│   ├── entity_linker.py     # Module 4: Wikidata entity resolution
│   ├── query_builder.py     # Module 5: SPARQL query construction
│   ├── graph_executor.py    # Module 6: SPARQL execution
│   ├── nlg.py               # Module 7: Answer generation
│   └── evaluator.py         # Module 8: Evaluation metrics
├── data/
│   ├── question_types.json  # Training corpus (280+ questions)
│   ├── relation_map.json    # NL phrases → Wikidata properties
│   ├── templates.json       # NLG answer templates
│   ├── eval_dataset.json    # Ground-truth QA pairs (55 questions)
│   └── ngram_model/         # Saved classifier model
├── tests/
│   ├── test_preprocessor.py
│   ├── test_classifier.py
│   ├── test_entity_linker.py
│   ├── test_query_builder.py
│   └── test_end_to_end.py
└── notebooks/
    ├── 01_ngram_training.ipynb
    └── 02_evaluation_analysis.ipynb
```

## License

Academic project — SRM University–AP, 2026.
