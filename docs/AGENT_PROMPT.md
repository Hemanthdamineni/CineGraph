You are an expert Python backend engineer. Your task is to fully implement a Domain-Specific Knowledge Graph Question Answering (KGQA) System for the Movie domain using Wikidata as the knowledge source.

Read the full implementation guide in `KGQA_Implementation_Guide.md` before writing any code. Do not deviate from the architecture, function signatures, file structure, or data schemas defined there.

---

## Your Task

Implement the complete project from scratch. Every module, every file, every data file. The system must be production-ready and runnable.

---

## Technology Stack (No Substitutions)

- Python 3.10+
- FastAPI + Uvicorn (HTTP server)
- spaCy `en_core_web_sm` (NLP preprocessing)
- NLTK (supporting NLP utilities)
- SPARQLWrapper (Wikidata querying)
- Pydantic v2 (data validation)
- pytest (testing)

---

## Architecture Summary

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

---

## What To Build (Complete List)

### Repository Layout
```
kgqa-movie/
├── main.py
├── requirements.txt
├── .env
├── pipeline/
│   ├── __init__.py         ← answer_question() orchestrator
│   ├── preprocessor.py
│   ├── classifier.py
│   ├── semantic_parser.py
│   ├── entity_linker.py
│   ├── query_builder.py
│   ├── graph_executor.py
│   ├── nlg.py
│   └── evaluator.py
├── data/
│   ├── question_types.json
│   ├── relation_map.json
│   ├── templates.json
│   └── eval_dataset.json
└── tests/
    ├── test_preprocessor.py
    ├── test_classifier.py
    ├── test_entity_linker.py
    ├── test_query_builder.py
    └── test_end_to_end.py
```

---

## Non-Negotiable Implementation Requirements

### Module 1 — Preprocessor
- Use spaCy `en_core_web_sm`
- Return a `PreprocessResult` TypedDict with: tokens (with pos/dep/ent_type), entities, noun_chunks, question_word, root_verb
- Never raise an exception — always return a valid dict

### Module 2 — Classifier
- Implement `NGramClassifier` class with `train()`, `predict()`, `save()`, `load()` methods
- Use trigram with bigram/unigram backoff
- Laplace (add-1) smoothing with vocabulary size V in denominator
- Use `<START>` and `<END>` padding tokens
- Support 8 question types: DIRECTOR, CAST, GENRE, RELEASE_YEAR, PLOT, AWARD, BOX_OFFICE, MULTI_HOP
- Train on `data/question_types.json` (create 30+ examples per type)
- Save trained model to `data/ngram_model/`

### Module 3 — Semantic Parser
- Return a `SemanticFrame` dataclass
- Fields: question_type, intent, primary_entity, primary_entity_type, secondary_entity, secondary_entity_type, relation, secondary_relation, temporal_constraint, is_multi_hop
- Entity extraction priority: NER > noun chunks > fallback
- Use `data/relation_map.json` for NL phrase → relation key mapping

### Module 4 — Entity Linker
- Hit `https://www.wikidata.org/w/api.php` with `wbsearchentities` action
- Disambiguation: exact match > "film"/"movie" in description > year match > first result
- In-memory cache to avoid duplicate API calls
- Return dict with `qid`, `label`, `description`, `found`

### Module 5 — Query Builder
- 7 SPARQL templates (see guide): SINGLE_HOP_LOOKUP, SINGLE_HOP_FILTER, BOOLEAN, MULTI_HOP_ACTOR, RELEASE_YEAR, GENRE, MULTI_HOP_TEMPORAL
- All queries must include the standard Wikidata PREFIX block (wd:, wdt:, wikibase:, bd:)
- Always add `SERVICE wikibase:label` for SELECT queries
- Return dict with: sparql, query_type, expected_var, template_used

### Module 6 — Graph Executor
- Use `requests` library (not SPARQLWrapper — direct HTTP is more reliable for rate limit handling)
- Set `User-Agent` header (Wikidata requires this)
- Accept header: `application/sparql-results+json`
- Handle HTTP 429 with 5s wait + one retry
- Parse SELECT and ASK responses
- Return dict with: success, results (list of strings), raw, error

### Module 7 — NLG
- Load templates from `data/templates.json`
- Select template key based on question_type + result count
- Format multi-value lists with Oxford comma: "A, B, and C"
- For >10 results: show first 10 then "... and N more"

### Module 8 — Evaluator
- Exact match and contains match metrics
- Per-type breakdown
- Entity linking rate
- Classifier accuracy
- Create `data/eval_dataset.json` with 50+ ground-truth QA pairs

### FastAPI Server
- POST `/ask` — takes `{"question": string}`, returns full answer dict
- GET `/evaluate` — runs evaluator, returns metrics
- GET `/health` — returns `{"status": "ok"}`

---

## Critical Rules

1. **All SPARQL queries must be tested against live Wikidata** — use the golden QIDs in the guide (e.g. Inception=Q25188, Nolan=Q25191) to verify
2. **The classifier must be trained before the server starts** — add training in a startup script or `if not model_exists: train()`
3. **Never crash on bad input** — every module catches its own exceptions and returns a graceful fallback
4. **Wikidata rate limits** — add `time.sleep(1)` between SPARQL calls in evaluation loops
5. **All 4 tests must pass** — `pytest tests/` should show 0 failures
6. **The pipeline trace must be populated** — every key in `pipeline_trace` must have real data, not None

---

## Multi-hop Support (Required)

Implement at minimum these multi-hop patterns:
1. Movies by director: `"What movies did Christopher Nolan direct?"` — filter movies by director QID
2. Cast of director's movies: `"Who starred in Christopher Nolan's films?"` — chain director → movies → cast
3. Movies by actor in a year: `"What movies did Leonardo DiCaprio make in 2010?"` — actor + year filter
4. Award-winning movies by director: `"Which Spielberg movies won Oscars?"` — director + award filter

---

## Data Files to Populate

### `data/question_types.json`
Minimum 30 questions per type. Include varied phrasings, different movie titles and person names.

### `data/eval_dataset.json`
Minimum 50 entries. Each must have: id, question, expected_answer (string or list), question_type, hop_count.
Use real Wikidata-verifiable answers — test each one against Wikidata before including it.

### `data/relation_map.json`
Map every reasonable English phrase for movie-domain relations to the canonical relation key.

### `data/templates.json`
One template per question_type × result_cardinality combination (single/multi/empty).

---

## Start Here (Implementation Order)

Do not skip steps or reorder them:

1. Create the full directory structure and all empty `__init__.py` files
2. Write `requirements.txt` and `.env`
3. Create all `data/` JSON files with full content
4. Implement `pipeline/preprocessor.py` — test with `python -c "from pipeline.preprocessor import preprocess; print(preprocess('Who directed Inception?'))"`
5. Implement `pipeline/classifier.py` — train and save model, verify it predicts DIRECTOR for "who directed inception"
6. Implement `pipeline/entity_linker.py` — verify `link_entity("Inception", "MOVIE")` returns Q25188
7. Implement `pipeline/semantic_parser.py`
8. Implement `pipeline/query_builder.py` — print a sample SPARQL to verify it looks correct
9. Implement `pipeline/graph_executor.py` — run a test query against live Wikidata
10. Implement `pipeline/nlg.py`
11. Implement `pipeline/__init__.py` with `answer_question()` orchestrator
12. Implement `pipeline/evaluator.py`
13. Implement `main.py` FastAPI server
14. Implement all 5 test files
15. Run `pytest tests/` and fix all failures
16. Run `uvicorn main:app --reload` and test with curl

---

## Verification Commands

After implementation, these must all work:

```bash
# Install deps
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Quick pipeline test
python -c "
from pipeline import answer_question
result = answer_question('Who directed Inception?')
print(result['answer'])
print(result['sparql_query'])
"

# Run tests
pytest tests/ -v

# Start server
uvicorn main:app --reload --port 8000

# Test endpoint
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Who directed Inception?"}'
```

Expected output for the pipeline test:
```
Inception was directed by Christopher Nolan.
SELECT ?valueLabel WHERE { wd:Q25188 wdt:P57 ?value . SERVICE wikibase:label { ... } }
```

---

Begin implementation now. Do not ask clarifying questions — everything you need is in this prompt and in `KGQA_Implementation_Guide.md`.
