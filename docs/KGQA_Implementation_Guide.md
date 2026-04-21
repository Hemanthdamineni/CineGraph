# Domain-Specific Knowledge Graph Question Answering System
## Complete Implementation Guide — Movie Domain (Wikidata)
> For AI Agent: Read every section before writing a single line of code. This doc is the single source of truth.

---

## 0. Project Identity

| Field | Value |
|---|---|
| Project Title | Domain-Specific Knowledge Graph QA System (Movie Domain) |
| Course | Natural Language Processing (CSE 423), SRM University–AP |
| Stack | Python 3.10+, FastAPI, spaCy, NLTK, SPARQLWrapper, Wikidata |
| Architecture | Hybrid Neural-Symbolic (Probabilistic NLP + Symbolic Graph Reasoning) |
| Input | Natural language question (English) |
| Output | Plain-English answer generated from structured SPARQL query results |

---

## 1. Repository Structure (Create Exactly This)

```
kgqa-movie/
│
├── main.py                         # FastAPI app entry point
├── requirements.txt
├── .env                            # SPARQL endpoint, model paths
├── README.md
│
├── pipeline/
│   ├── __init__.py
│   ├── preprocessor.py             # Module 1: Tokenization, POS, Dep Parsing
│   ├── classifier.py               # Module 2: N-gram question classifier
│   ├── semantic_parser.py          # Module 3: Intent + entity + relation extraction
│   ├── entity_linker.py            # Module 4: Text → Wikidata QID
│   ├── query_builder.py            # Module 5: SPARQL query construction
│   ├── graph_executor.py           # Module 6: Execute SPARQL over Wikidata
│   ├── nlg.py                      # Module 7: Template-based answer generation
│   └── evaluator.py                # Module 8: Accuracy + baseline comparison
│
├── data/
│   ├── question_types.json         # Label definitions for classifier
│   ├── relation_map.json           # NL relation phrase → Wikidata property ID
│   ├── templates.json              # NLG answer templates per question type
│   ├── eval_dataset.json           # Ground-truth QA pairs for evaluation
│   └── ngram_model/                # Saved n-gram model artifacts
│       ├── unigram.pkl
│       ├── bigram.pkl
│       └── trigram.pkl
│
├── tests/
│   ├── test_preprocessor.py
│   ├── test_classifier.py
│   ├── test_entity_linker.py
│   ├── test_query_builder.py
│   └── test_end_to_end.py
│
└── notebooks/
    ├── 01_ngram_training.ipynb
    └── 02_evaluation_analysis.ipynb
```

---

## 2. Dependencies (`requirements.txt`)

```
fastapi==0.111.0
uvicorn==0.29.0
spacy==3.7.4
nltk==3.8.1
SPARQLWrapper==2.0.0
requests==2.31.0
python-dotenv==1.0.1
pydantic==2.7.1
scikit-learn==1.4.2
numpy==1.26.4
pandas==2.2.2
httpx==0.27.0
pytest==8.2.0
```

**After installing, also run:**
```bash
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords'); nltk.download('wordnet')"
```

---

## 3. Environment Variables (`.env`)

```env
SPARQL_ENDPOINT=https://query.wikidata.org/sparql
SPARQL_USER_AGENT=KGQAMovieBot/1.0 (student project; contact@example.com)
WIKIDATA_ENTITY_SEARCH=https://www.wikidata.org/w/api.php
SPARQL_TIMEOUT=30
LOG_LEVEL=INFO
```

---

## 4. Module 1 — Preprocessor (`pipeline/preprocessor.py`)

### Purpose
Takes raw question string → returns structured NLP analysis dict used by all downstream modules.

### What It Must Do
1. Lowercase + strip whitespace
2. Tokenize using spaCy
3. POS tag every token
4. Dependency parse (head, dep label, children)
5. Named Entity Recognition (identify PERSON, ORG, WORK_OF_ART, etc.)
6. Extract noun chunks
7. Identify question word (who/what/when/where/which/how)

### Exact Function Signatures

```python
import spacy
from typing import TypedDict, List

nlp = spacy.load("en_core_web_sm")

class TokenInfo(TypedDict):
    text: str
    lemma: str
    pos: str          # NOUN, VERB, PROPN, etc.
    tag: str          # Fine-grained POS
    dep: str          # nsubj, dobj, prep, etc.
    head: str         # head token text
    is_stop: bool
    ent_type: str     # PERSON, ORG, WORK_OF_ART, DATE, "" if none

class PreprocessResult(TypedDict):
    original: str
    normalized: str
    tokens: List[TokenInfo]
    entities: List[dict]       # [{"text": "Inception", "label": "WORK_OF_ART", "start": 0, "end": 9}]
    noun_chunks: List[str]
    question_word: str         # "who", "what", "when", "where", "which", "how", "is", "did", ""
    root_verb: str             # lemma of root token


def preprocess(question: str) -> PreprocessResult:
    """
    Main entry point. Returns full NLP analysis of the question.
    """
    ...

def get_question_word(doc) -> str:
    """
    Returns the WH-word or auxiliary (who/what/when/where/which/how/is/did/does).
    Check first token first, then scan all tokens for WH POS tags.
    """
    ...

def get_root_verb(doc) -> str:
    """
    Returns lemma of the syntactic root if it is a VERB, else empty string.
    """
    ...
```

### Implementation Notes
- Use `doc.ents` for named entities. Map spaCy NER labels to our simplified labels:
  - `PERSON` → `PERSON`
  - `WORK_OF_ART`, `PRODUCT` → `MOVIE`
  - `ORG` → `ORG`
  - `DATE`, `TIME` → `DATE`
  - `GPE`, `LOC` → `LOCATION`
- Noun chunks: filter out chunks that are pure stop words
- Always return a valid `PreprocessResult` even if input is malformed; never raise

---

## 5. Module 2 — Question Classifier (`pipeline/classifier.py`)

### Purpose
Assigns one of the 8 question types to the preprocessed question using an N-gram language model with Laplace smoothing.

### Question Type Taxonomy

| Type ID | Label | Example |
|---|---|---|
| `DIRECTOR` | Who directed X? | "Who directed Inception?" |
| `CAST` | Who acted in X? | "Who starred in The Dark Knight?" |
| `GENRE` | What genre is X? | "What genre is Parasite?" |
| `RELEASE_YEAR` | When was X released? | "When did Interstellar come out?" |
| `PLOT` | What is X about? | "What is the plot of Memento?" |
| `AWARD` | Did X win awards? | "Did La La Land win any Oscars?" |
| `BOX_OFFICE` | How much did X earn? | "What was the budget of Avengers?" |
| `MULTI_HOP` | Complex multi-step | "Who directed the movie that starred Leo DiCaprio in 2010?" |

### N-gram Model Architecture

**Training:**
- Build unigram, bigram, trigram frequency dictionaries from a training corpus of labeled questions
- Apply Laplace (add-1) smoothing for zero probabilities
- Store vocabulary size V for smoothing denominator

**Prediction:**
- For each question type C, compute log P(question | C) using trigram with backoff:
  - Use trigram if trigram count > 0
  - Back off to bigram if bigram count > 0
  - Back off to unigram otherwise
  - Laplace smoothing for any unseen n-gram
- Return argmax class

### Training Data
Create at least 30 questions per type in `data/question_types.json`:
```json
{
  "DIRECTOR": [
    "who directed inception",
    "who was the director of the dark knight",
    "who made interstellar",
    ...
  ],
  "CAST": [...],
  ...
}
```

### Exact Function Signatures

```python
class NGramClassifier:
    def __init__(self, n: int = 3):
        self.n = n
        self.models = {}     # {class_label: {ngram_tuple: count}}
        self.class_priors = {}
        self.vocab = set()

    def train(self, data: dict[str, list[str]]) -> None:
        """data = {class_label: [question_strings]}"""
        ...

    def predict(self, question: str) -> tuple[str, dict[str, float]]:
        """Returns (predicted_class, {class: log_prob}) """
        ...

    def save(self, path: str) -> None:
        """Pickle model to path"""
        ...

    @classmethod
    def load(cls, path: str) -> "NGramClassifier":
        """Load from pickle"""
        ...

def classify_question(normalized_question: str) -> dict:
    """
    Public API. Loads model from data/ngram_model/, returns:
    {"type": "DIRECTOR", "confidence": 0.87, "all_scores": {...}}
    """
    ...
```

### Implementation Notes
- Tokenize using `.split()` for the n-gram model (keep it simple, use spaCy only in preprocessor)
- Add `<START>` and `<END>` markers to each question sequence before building n-grams
- Log-probabilities to avoid underflow: `log(P(w|h)) = log(count(h,w) + 1) - log(count(h) + V)`
- At inference, also use the preprocessed `question_word` as a strong prior signal (if `question_word == "who"`, upweight DIRECTOR/CAST; if `question_word == "when"`, upweight RELEASE_YEAR)

---

## 6. Module 3 — Semantic Parser (`pipeline/semantic_parser.py`)

### Purpose
Produces a structured **Semantic Frame** from the question — the canonical internal representation that drives SPARQL generation.

### Semantic Frame Schema

```python
from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class SemanticFrame:
    question_type: str              # From classifier
    intent: str                     # "LOOKUP", "FILTER", "AGGREGATE", "BOOLEAN"
    primary_entity: str             # Main entity text (e.g. "Inception")
    primary_entity_type: str        # "MOVIE", "PERSON", "DIRECTOR", etc.
    secondary_entity: Optional[str] # For multi-hop (e.g. actor name)
    secondary_entity_type: Optional[str]
    relation: str                   # Wikidata property name key (e.g. "director")
    secondary_relation: Optional[str]  # For multi-hop
    temporal_constraint: Optional[str] # e.g. "2010"
    is_multi_hop: bool = False
    raw_question: str = ""
    confidence: float = 0.0
```

### Intent Types
- `LOOKUP` — retrieve a property value (e.g. "who directed X")
- `FILTER` — retrieve items matching a filter (e.g. "movies directed by Nolan")
- `BOOLEAN` — yes/no answer (e.g. "did X win an Oscar")
- `AGGREGATE` — count/list (e.g. "how many movies did X direct")

### Relation Extraction

Use the file `data/relation_map.json` to map natural language phrases to canonical relation keys:

```json
{
  "directed": "director",
  "director": "director",
  "who made": "director",
  "starred in": "cast_member",
  "acted in": "cast_member",
  "cast": "cast_member",
  "genre": "genre",
  "what kind": "genre",
  "released": "publication_date",
  "came out": "publication_date",
  "release year": "publication_date",
  "based on": "based_on",
  "won": "award_received",
  "award": "award_received",
  "budget": "budget",
  "box office": "box_office",
  "earned": "box_office",
  "produced by": "producer",
  "written by": "screenwriter",
  "music by": "composer",
  "language": "original_language",
  "country": "country_of_origin",
  "runtime": "duration",
  "plot": "description"
}
```

### Entity Extraction Logic

```python
def extract_primary_entity(preprocess_result: dict, question_type: str) -> tuple[str, str]:
    """
    Returns (entity_text, entity_type).
    
    Strategy:
    1. If NER found WORK_OF_ART or MOVIE → that's the movie entity
    2. If NER found PERSON → that's the person entity
    3. Fallback: use noun chunks after filtering question words and stop words
    4. For DIRECTOR/CAST/GENRE/RELEASE_YEAR → primary entity is always the MOVIE
    5. For FILTER questions ("movies by Nolan") → primary entity is the PERSON
    """
    ...
```

### Exact Function Signatures

```python
def parse(preprocess_result: dict, classification: dict) -> SemanticFrame:
    """
    Master function. Takes output of preprocess() and classify_question().
    Returns filled SemanticFrame.
    """
    ...

def detect_multi_hop(preprocess_result: dict) -> bool:
    """
    Returns True if question contains multiple relational clauses.
    Heuristic: check for relative pronouns (who, that, which) after initial question word,
    or presence of both a MOVIE and a PERSON entity.
    """
    ...

def extract_temporal_constraint(preprocess_result: dict) -> Optional[str]:
    """
    Looks for 4-digit year in tokens or DATE entities.
    Returns year string like "2010" or None.
    """
    ...
```

---

## 7. Module 4 — Entity Linker (`pipeline/entity_linker.py`)

### Purpose
Maps entity text strings (e.g. "Inception") to Wikidata QIDs (e.g. "Q25188").

### Wikidata Entity Search API

**Endpoint:** `https://www.wikidata.org/w/api.php`

**Params for search:**
```python
params = {
    "action": "wbsearchentities",
    "search": entity_text,
    "language": "en",
    "type": "item",
    "limit": 5,
    "format": "json"
}
```

**Response structure:**
```json
{
  "search": [
    {
      "id": "Q25188",
      "label": "Inception",
      "description": "2010 film directed by Christopher Nolan",
      "url": "https://www.wikidata.org/wiki/Q25188"
    }
  ]
}
```

### Disambiguation Strategy
When multiple candidates are returned:
1. **Exact label match** → pick first exact match
2. **Movie entity** → prefer candidate whose description contains "film" or "movie"
3. **Person entity** → prefer candidate whose description contains "director", "actor", "actress", "filmmaker"
4. **Year hint** → if `temporal_constraint` is set, prefer candidate whose description contains that year
5. **Fallback** → pick first result

### Caching
- Use a simple in-memory dict `_cache: dict[str, str]` mapping `entity_text → QID`
- Cache persists for process lifetime (no Redis needed)

### Exact Function Signatures

```python
def link_entity(entity_text: str, entity_type: str = "", year_hint: str = "") -> dict:
    """
    Returns:
    {
        "qid": "Q25188",
        "label": "Inception",
        "description": "2010 film directed by Christopher Nolan",
        "found": True
    }
    Returns {"found": False, "qid": None} if nothing found.
    """
    ...

def search_wikidata(entity_text: str, limit: int = 5) -> list[dict]:
    """Raw API call, returns list of candidate dicts."""
    ...

def disambiguate(candidates: list[dict], entity_type: str, year_hint: str) -> dict:
    """Apply disambiguation strategy. Returns best candidate."""
    ...
```

### Wikidata Property ID Map

Store in `data/relation_map.json` — canonical relation key → Wikidata property ID:

```json
{
  "director": "P57",
  "cast_member": "P161",
  "genre": "P136",
  "publication_date": "P577",
  "award_received": "P166",
  "budget": "P2130",
  "box_office": "P2142",
  "producer": "P162",
  "screenwriter": "P58",
  "composer": "P86",
  "original_language": "P364",
  "country_of_origin": "P495",
  "duration": "P2047",
  "based_on": "P144",
  "part_of_series": "P179",
  "distributor": "P750",
  "production_company": "P272",
  "main_subject": "P921",
  "narrative_location": "P840"
}
```

---

## 8. Module 5 — Query Builder (`pipeline/query_builder.py`)

### Purpose
Converts a `SemanticFrame` + linked entity QIDs into a valid SPARQL query string.

### SPARQL Query Templates

**Template 1: Single-hop LOOKUP (get property of movie)**
```sparql
SELECT ?valueLabel WHERE {
  wd:{MOVIE_QID} wdt:{PROPERTY_ID} ?value .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
LIMIT 10
```
*Example: Who directed Inception? → wd:Q25188 wdt:P57 ?value*

**Template 2: Single-hop FILTER (get movies by person)**
```sparql
SELECT ?movieLabel WHERE {
  ?movie wdt:P31 wd:Q11424 .       # instance of: film
  ?movie wdt:{PROPERTY_ID} wd:{PERSON_QID} .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
LIMIT 20
```
*Example: Movies directed by Nolan*

**Template 3: Boolean (did movie win award)**
```sparql
ASK {
  wd:{MOVIE_QID} wdt:P166 ?award .
}
```

**Template 4: Multi-hop (actors in movies directed by X)**
```sparql
SELECT DISTINCT ?actorLabel WHERE {
  ?movie wdt:P31 wd:Q11424 .
  ?movie wdt:P57 wd:{DIRECTOR_QID} .
  ?movie wdt:P161 ?actor .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
LIMIT 20
```

**Template 5: Release year lookup**
```sparql
SELECT ?date WHERE {
  wd:{MOVIE_QID} wdt:P577 ?date .
}
LIMIT 1
```

**Template 6: Genre lookup**
```sparql
SELECT ?genreLabel WHERE {
  wd:{MOVIE_QID} wdt:P136 ?genre .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
```

**Template 7: Multi-hop with temporal constraint**
```sparql
SELECT DISTINCT ?movieLabel WHERE {
  ?movie wdt:P31 wd:Q11424 .
  ?movie wdt:P161 wd:{ACTOR_QID} .
  ?movie wdt:P577 ?date .
  FILTER(YEAR(?date) = {YEAR})
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
LIMIT 10
```

### Exact Function Signatures

```python
def build_query(frame: SemanticFrame, entity_qids: dict) -> dict:
    """
    entity_qids = {
      "primary": {"qid": "Q25188", "label": "Inception"},
      "secondary": {"qid": "Q...", "label": "..."} or None
    }
    
    Returns:
    {
      "sparql": "SELECT ?valueLabel WHERE {...}",
      "query_type": "SELECT" | "ASK",
      "expected_var": "valueLabel",
      "template_used": "SINGLE_HOP_LOOKUP"
    }
    """
    ...

def select_template(frame: SemanticFrame) -> str:
    """Returns template name based on frame attributes."""
    ...

def fill_template(template_name: str, frame: SemanticFrame, entity_qids: dict) -> str:
    """Substitutes QIDs and property IDs into template string."""
    ...
```

### Property ID Lookup

```python
PROPERTY_MAP = {
    "director": "P57",
    "cast_member": "P161",
    "genre": "P136",
    "publication_date": "P577",
    "award_received": "P166",
    "budget": "P2130",
    "box_office": "P2142",
    "producer": "P162",
    "screenwriter": "P58",
    "composer": "P86",
    "original_language": "P364",
    "country_of_origin": "P495",
    "duration": "P2047"
}
```

---

## 9. Module 6 — Graph Executor (`pipeline/graph_executor.py`)

### Purpose
Executes SPARQL queries against the Wikidata SPARQL endpoint and returns structured results.

### SPARQL Endpoint Details
- **URL:** `https://query.wikidata.org/sparql`
- **Method:** GET (for SELECT/ASK), with query as URL param
- **Headers:** Must include `User-Agent` (Wikidata requires it) and `Accept: application/sparql-results+json`
- **Rate limiting:** 1 request per second recommended; add `time.sleep(1)` between consecutive calls

### Response Format (SELECT)
```json
{
  "results": {
    "bindings": [
      {"valueLabel": {"type": "literal", "value": "Christopher Nolan"}},
      ...
    ]
  }
}
```

### Response Format (ASK)
```json
{"boolean": true}
```

### Exact Function Signatures

```python
def execute_query(query_dict: dict) -> dict:
    """
    query_dict is output of build_query().
    
    Returns:
    {
      "success": True,
      "query_type": "SELECT",
      "results": ["Christopher Nolan"],   # list of string values
      "raw": {...},                        # full API response
      "error": None
    }
    
    On failure:
    {
      "success": False,
      "results": [],
      "error": "Timeout / HTTP 429 / SPARQL parse error"
    }
    """
    ...

def parse_select_results(raw: dict, expected_var: str) -> list[str]:
    """
    Extracts list of string values for expected_var from bindings.
    Handles date formatting: if value matches ISO date, extract year only.
    """
    ...

def parse_ask_result(raw: dict) -> bool:
    """Returns boolean from ASK response."""
    ...
```

### Error Handling
- HTTP 429 (rate limited): Wait 5s and retry once
- HTTP 500/503: Return failure with error message
- Timeout (>30s): Return failure
- Empty results: Return `{"success": True, "results": [], "error": None}` — empty is valid

---

## 10. Module 7 — NLG (`pipeline/nlg.py`)

### Purpose
Converts raw SPARQL results into natural-sounding English answers using templates.

### Template Definitions (`data/templates.json`)

```json
{
  "DIRECTOR_single": "{movie} was directed by {value}.",
  "DIRECTOR_empty": "I could not find the director of {movie} in Wikidata.",
  "CAST_single": "{value} appeared in {movie}.",
  "CAST_multi": "The cast of {movie} includes: {value_list}.",
  "CAST_empty": "I could not find cast information for {movie}.",
  "GENRE_single": "{movie} is a {value} film.",
  "GENRE_multi": "{movie} belongs to the following genres: {value_list}.",
  "GENRE_empty": "Genre information for {movie} is not available.",
  "RELEASE_YEAR_single": "{movie} was released in {value}.",
  "RELEASE_YEAR_empty": "The release date of {movie} is not available.",
  "AWARD_true": "Yes, {movie} has received awards according to Wikidata.",
  "AWARD_false": "Wikidata does not list any awards for {movie}.",
  "BOX_OFFICE_single": "The box office earnings for {movie} are recorded as {value}.",
  "BOX_OFFICE_empty": "Box office data for {movie} is not available.",
  "FILTER_multi": "Here are movies matching your query: {value_list}.",
  "FILTER_empty": "No movies were found matching that criteria.",
  "MULTI_HOP_multi": "Based on the knowledge graph: {value_list}.",
  "MULTI_HOP_empty": "No results found for that multi-step query.",
  "DEFAULT_single": "The answer is: {value}.",
  "DEFAULT_multi": "Found the following results: {value_list}.",
  "DEFAULT_empty": "I could not find an answer to that question."
}
```

### Exact Function Signatures

```python
def generate_answer(
    frame: SemanticFrame,
    execution_result: dict,
    entity_labels: dict
) -> dict:
    """
    entity_labels = {"primary": "Inception", "secondary": "Christopher Nolan"}
    
    Returns:
    {
      "answer": "Inception was directed by Christopher Nolan.",
      "template_used": "DIRECTOR_single",
      "result_count": 1
    }
    """
    ...

def format_list(values: list[str], max_items: int = 10) -> str:
    """
    Formats a list for display.
    ['A','B','C'] → 'A, B, and C'
    If > max_items: show first max_items then '... and N more'
    """
    ...

def select_template_key(frame: SemanticFrame, results: list, is_boolean: bool) -> str:
    """Returns the right key for templates.json."""
    ...
```

---

## 11. Module 8 — Evaluator (`pipeline/evaluator.py`)

### Evaluation Dataset Format (`data/eval_dataset.json`)

```json
[
  {
    "id": "eval_001",
    "question": "Who directed Inception?",
    "expected_answer": "Christopher Nolan",
    "question_type": "DIRECTOR",
    "hop_count": 1
  },
  {
    "id": "eval_002", 
    "question": "What genre is Parasite?",
    "expected_answer": ["thriller", "drama"],
    "question_type": "GENRE",
    "hop_count": 1
  },
  ...
]
```
**Create at least 50 evaluation examples covering all 8 question types.**

### Metrics to Compute

| Metric | Formula | Notes |
|---|---|---|
| Exact Match (EM) | predicted == expected (case-insensitive) | For single-value answers |
| Contains Match | expected in predicted_list | For multi-value answers |
| Question-Type Accuracy | Correct classified / total | Per-type breakdown |
| Entity Linking Rate | QIDs found / total | % of entities successfully linked |

### Baseline Comparison
The baseline is a direct Anthropic API call (or any LLM API) with the same question. Compare:
- Factual accuracy on same eval set
- Explainability (KGQA provides SPARQL trace; LLM does not)
- Hallucination rate (manual annotation of 20 samples)

### Exact Function Signatures

```python
def evaluate_system(eval_dataset: list[dict], pipeline_fn) -> dict:
    """
    pipeline_fn: callable that takes question string, returns answer string
    
    Returns:
    {
      "overall_exact_match": 0.74,
      "overall_contains_match": 0.81,
      "per_type": {
        "DIRECTOR": {"em": 0.90, "cm": 0.90, "count": 10},
        "CAST": {"em": 0.60, "cm": 0.75, "count": 10},
        ...
      },
      "entity_linking_rate": 0.88,
      "classifier_accuracy": 0.86
    }
    """
    ...

def normalize_answer(answer: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    ...
```

---

## 12. Main Pipeline Orchestrator

### `pipeline/__init__.py` — The Full Pipeline

```python
def answer_question(question: str) -> dict:
    """
    Full pipeline. Returns:
    {
      "question": "Who directed Inception?",
      "answer": "Inception was directed by Christopher Nolan.",
      "question_type": "DIRECTOR",
      "primary_entity": {"text": "Inception", "qid": "Q25188"},
      "sparql_query": "SELECT ?valueLabel WHERE {...}",
      "raw_results": ["Christopher Nolan"],
      "confidence": 0.87,
      "pipeline_trace": {
        "preprocess": {...},
        "classification": {...},
        "semantic_frame": {...},
        "entity_linking": {...},
        "query": {...},
        "execution": {...}
      }
    }
    """
    # Step 1
    preprocess_result = preprocess(question)
    
    # Step 2
    classification = classify_question(preprocess_result["normalized"])
    
    # Step 3
    frame = parse(preprocess_result, classification)
    
    # Step 4
    primary_linked = link_entity(
        frame.primary_entity,
        frame.primary_entity_type,
        frame.temporal_constraint or ""
    )
    secondary_linked = None
    if frame.secondary_entity:
        secondary_linked = link_entity(
            frame.secondary_entity,
            frame.secondary_entity_type or "",
            frame.temporal_constraint or ""
        )
    
    entity_qids = {
        "primary": primary_linked,
        "secondary": secondary_linked
    }
    
    # Step 5
    query_dict = build_query(frame, entity_qids)
    
    # Step 6
    execution_result = execute_query(query_dict)
    
    # Step 7
    entity_labels = {
        "primary": primary_linked.get("label", frame.primary_entity),
        "secondary": secondary_linked.get("label", frame.secondary_entity) if secondary_linked else None
    }
    answer_dict = generate_answer(frame, execution_result, entity_labels)
    
    return {
        "question": question,
        "answer": answer_dict["answer"],
        "question_type": frame.question_type,
        "primary_entity": {"text": frame.primary_entity, "qid": primary_linked.get("qid")},
        "sparql_query": query_dict.get("sparql"),
        "raw_results": execution_result.get("results", []),
        "confidence": classification.get("confidence", 0.0),
        "pipeline_trace": {
            "preprocess": preprocess_result,
            "classification": classification,
            "semantic_frame": vars(frame),
            "entity_linking": entity_qids,
            "query": query_dict,
            "execution": execution_result
        }
    }
```

---

## 13. FastAPI Server (`main.py`)

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pipeline import answer_question
from pipeline.evaluator import evaluate_system
import json

app = FastAPI(title="KGQA Movie System", version="1.0")

class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    question: str
    answer: str
    question_type: str
    sparql_query: str | None
    confidence: float
    primary_entity: dict

@app.post("/ask", response_model=QuestionResponse)
async def ask(req: QuestionRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    result = answer_question(req.question)
    return result

@app.get("/evaluate")
async def run_evaluation():
    with open("data/eval_dataset.json") as f:
        dataset = json.load(f)
    metrics = evaluate_system(dataset, lambda q: answer_question(q)["answer"])
    return metrics

@app.get("/health")
async def health():
    return {"status": "ok"}
```

**Run with:** `uvicorn main:app --reload --port 8000`

---

## 14. Data Files to Create

### `data/question_types.json` — Training corpus
At minimum 30 questions per type (8 types = 240+ questions total). Write varied phrasings.

### `data/eval_dataset.json` — Ground truth
50+ questions with known correct answers from Wikidata. Cover all types and include 5+ multi-hop.

### `data/relation_map.json` — NL phrases → relation keys
Covered in Module 3 section above.

### `data/templates.json`
Covered in Module 7 section above.

---

## 15. Multi-hop Query Examples (Must Work)

| Question | Hops | SPARQL Strategy |
|---|---|---|
| "Who starred in the movies directed by Christopher Nolan?" | 2 | Get Nolan QID → get all his movies → get cast of each |
| "What genre are the films Leonardo DiCaprio appeared in?" | 2 | Get DiCaprio QID → get his movies → get genres |
| "Which movies directed by Spielberg won an Oscar?" | 2 | Get Spielberg QID → his movies → filter by award |
| "Who directed the movie where Tom Hanks played Forrest Gump?" | 2 | Identify movie "Forrest Gump" → get director |

For multi-hop, build the SPARQL with chained triple patterns in a single query (not multiple round trips).

---

## 16. Error Handling Strategy

| Scenario | Handler |
|---|---|
| Entity not found in Wikidata | Return `answer = "I couldn't find {entity} in the knowledge graph."` |
| SPARQL query timeout | Retry once; if fails return `"The knowledge graph query timed out."` |
| Empty SPARQL results | Use `_empty` template variant |
| Classifier low confidence (<0.4) | Add disclaimer: `"(Note: question type was uncertain)"` |
| Malformed question | Preprocess gracefully; never crash |
| Rate limit (HTTP 429) | Wait 5s, retry once |

---

## 17. Testing Strategy (`tests/`)

### `test_preprocessor.py`
- Test tokenization on 10 sample questions
- Assert question_word extracted correctly for who/what/when/where
- Assert NER finds movie titles (WORK_OF_ART) correctly

### `test_classifier.py`
- Train on sample data
- Assert correct type for 5 unambiguous questions
- Assert top-2 recall on 10 questions

### `test_entity_linker.py`
- Assert `link_entity("Inception", "MOVIE")` returns QID Q25188
- Assert `link_entity("Christopher Nolan", "PERSON")` returns Q25191
- Test disambiguation: "Batman" with year "2008" should prefer The Dark Knight

### `test_query_builder.py`
- Assert generated SPARQL is syntactically valid (check for SELECT/ASK, WHERE, closing braces)
- Assert correct property IDs used per question type

### `test_end_to_end.py`
- 10 golden questions with exact expected answers
- Must pass at least 7/10

---

## 18. Wikidata Movie Domain QIDs (Quick Reference)

| Entity | QID |
|---|---|
| Film (class) | Q11424 |
| Inception (2010) | Q25188 |
| The Dark Knight | Q162255 |
| Interstellar | Q11621932 |
| Parasite (2019) | Q82372 |
| The Godfather | Q47703 |
| Forrest Gump | Q134773 |
| La La Land | Q23095788 |
| Christopher Nolan | Q25191 |
| Leonardo DiCaprio | Q38111 |
| Steven Spielberg | Q8877 |
| Tom Hanks | Q2263 |
| Action (genre) | Q188473 |
| Drama (genre) | Q130232 |
| Science fiction (genre) | Q24925 |
| Thriller (genre) | Q2484376 |
| Academy Award | Q19020 |

---

## 19. Wikidata SPARQL Prefix Block

**Always prepend this to every SPARQL query:**

```sparql
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX bd: <http://www.bigdata.com/rdf#>
```

---

## 20. Deliverables Checklist

- [ ] All 8 pipeline modules implemented and importable
- [ ] FastAPI server starts without errors
- [ ] `/ask` endpoint returns valid JSON for any English question
- [ ] N-gram classifier trained and saved to `data/ngram_model/`
- [ ] Entity linker resolves common movie/person names to QIDs
- [ ] Single-hop queries work for all 7 single-hop types
- [ ] At least 4 multi-hop query patterns work
- [ ] Evaluation script produces metric report
- [ ] All 4 tests pass
- [ ] `README.md` with setup and example curl commands

---

## 21. Example Curl Commands (for README)

```bash
# Single hop
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who directed Inception?"}'

# Multi-hop
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What movies did Christopher Nolan direct?"}'

# Run evaluation
curl http://localhost:8000/evaluate
```

---

## 22. Implementation Order (Do This In Sequence)

1. Set up project structure and `requirements.txt`
2. Create all `data/` JSON files (training data first)
3. Implement `preprocessor.py` and test it manually
4. Implement `classifier.py`, train on data, save model
5. Implement `entity_linker.py` — test with known QIDs
6. Implement `semantic_parser.py`
7. Implement `query_builder.py`
8. Implement `graph_executor.py` — test against live Wikidata
9. Implement `nlg.py`
10. Wire up `pipeline/__init__.py`
11. Implement `evaluator.py`
12. Create `main.py` FastAPI server
13. Write tests
14. Run evaluation and document results
