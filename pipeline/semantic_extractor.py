"""
Semantic Extractor — spaCy dependency tree + Sentence-BERT relation matching.

Replaces regex-based extraction with true semantic analysis:
1. Dep-tree entity extraction: walks grammatical roles to find entities
2. SBERT relation matching: compares question to relation descriptions via cosine similarity
"""

import os
import logging
from typing import Optional

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logger = logging.getLogger(__name__)

# ── Lazy-loaded SBERT model ──
_sbert_model = None


def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading Sentence-BERT model (all-MiniLM-L6-v2)...")
        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Sentence-BERT loaded.")
    return _sbert_model


# ── Relation descriptions for semantic matching ──
RELATION_DESCRIPTIONS = {
    "director": "who directed or made the film, the filmmaker",
    "cast_member": "who starred or acted in the movie, the actors and cast",
    "genre": "what type or genre or category of film it is",
    "publication_date": "when the movie was released, the release year or date",
    "award_received": "what awards the movie won, oscar, prize, nomination",
    "box_office": "how much money the movie earned, grossed, revenue, box office",
    "producer": "who produced the film, the production company",
    "composer": "who composed the music, soundtrack, or score",
    "original_language": "what language the film is in, spoken language",
    "country_of_origin": "what country the film is from, where it was made",
    "duration": "how long the movie is, the runtime or duration",
    "description": "what the movie is about, the plot, story, synopsis",
}

# Pre-compute relation embeddings (done once at first call)
_relation_embeddings = None
_relation_keys = None


def _get_relation_embeddings():
    global _relation_embeddings, _relation_keys
    if _relation_embeddings is None:
        model = _get_sbert()
        _relation_keys = list(RELATION_DESCRIPTIONS.keys())
        _relation_embeddings = model.encode(
            [RELATION_DESCRIPTIONS[k] for k in _relation_keys],
            convert_to_tensor=True
        )
    return _relation_keys, _relation_embeddings


# ────────────────────────────────────────────────────────────────
# 1. DEP-TREE ENTITY EXTRACTION
# ────────────────────────────────────────────────────────────────

# Words that should never be treated as entities
_SKIP_WORDS = {
    "what", "who", "when", "where", "which", "how", "did", "does", "do",
    "was", "were", "is", "are", "has", "have", "had", "the", "a", "an",
    "movie", "movies", "film", "films", "genre", "genres", "oscar", "oscars",
    "award", "awards", "much", "many", "long", "kind", "type", "some",
}


def dep_tree_extract_entity(tokens: list[dict]) -> Optional[tuple[str, str]]:
    """
    Walk the spaCy dependency tree to extract the primary entity.

    Strategy by dep role priority:
      1. dobj (direct object of ROOT verb): "Who directed [Inception]?"
      2. pobj (prepositional object): "Who starred in [The Dark Knight]?"
      3. nsubj that is PROPN: "Did [Parasite] win...?", "[Interstellar] is..."
      4. PROPN compound chains: collect contiguous proper nouns

    Returns (entity_text, entity_type) or None.
    """
    if not tokens:
        return None

    # Build index: find ROOT, collect by dep role
    root_idx = None
    dobj_spans = []
    pobj_spans = []
    nsubj_spans = []

    for i, t in enumerate(tokens):
        if t.get("dep") == "ROOT":
            root_idx = i

    # Collect spans by role
    for i, t in enumerate(tokens):
        dep = t.get("dep", "")
        pos = t.get("pos", "")
        text = t.get("text", "")

        if text.lower() in _SKIP_WORDS or pos == "PUNCT":
            continue

        if dep == "dobj" and pos in ("PROPN", "NOUN"):
            span = _expand_compound(tokens, i)
            dobj_spans.append((span, pos))

        elif dep == "pobj" and pos in ("PROPN", "NOUN"):
            span = _expand_compound(tokens, i)
            pobj_spans.append((span, pos))

        elif dep == "nsubj" and pos == "PROPN":
            span = _expand_compound(tokens, i)
            nsubj_spans.append((span, pos))

        elif dep == "nsubj" and pos == "NOUN" and t.get("text", "")[0].isupper():
            span = _expand_compound(tokens, i)
            nsubj_spans.append((span, pos))

        elif dep == "advmod" and pos == "PROPN":
            # Handles "Who produced Titanic?" where Titanic is advmod
            span = _expand_compound(tokens, i)
            dobj_spans.append((span, pos))

    # Priority: ALL PROPN spans first (regardless of dep role), then NOUN spans
    # This ensures "Interstellar" (PROPN pobj) beats "music" (NOUN dobj)
    propn_all = []
    noun_all = []
    for spans in [dobj_spans, pobj_spans, nsubj_spans]:
        for span_text, pos in spans:
            if span_text.lower() not in _SKIP_WORDS and len(span_text) > 1:
                if pos == "PROPN":
                    propn_all.append(span_text)
                else:
                    noun_all.append(span_text)

    # Return first PROPN match
    for span_text in propn_all:
        return span_text, "MOVIE"

    # Then first NOUN match
    for span_text in noun_all:
        return span_text, "MOVIE"

    # Fallback: any PROPN chain
    propn_spans = _collect_propn_chains(tokens)
    for span in propn_spans:
        if span.lower() not in _SKIP_WORDS:
            return span, "MOVIE"

    return None


def _expand_compound(tokens: list[dict], head_idx: int) -> str:
    """
    Expand a token into its full compound span.
    E.g., for "Knight" in "The Dark Knight", collects compound children + det.
    """
    parts = []

    # Collect preceding compounds and determiners
    for i in range(max(0, head_idx - 5), head_idx):
        t = tokens[i]
        if t.get("head") == tokens[head_idx].get("text"):
            if t.get("dep") in ("compound", "amod", "flat", "flat:name"):
                parts.append((i, t["text"]))
            elif t.get("dep") == "det" and t.get("text", "").lower() in ("the", "a"):
                parts.append((i, t["text"]))

    # Add the head itself
    parts.append((head_idx, tokens[head_idx]["text"]))

    # Collect following compounds
    for i in range(head_idx + 1, min(len(tokens), head_idx + 4)):
        t = tokens[i]
        if t.get("head") == tokens[head_idx].get("text"):
            if t.get("dep") in ("compound", "flat", "flat:name"):
                parts.append((i, t["text"]))

    parts.sort(key=lambda x: x[0])
    return " ".join(p[1] for p in parts)


def _collect_propn_chains(tokens: list[dict]) -> list[str]:
    """Collect contiguous PROPN chains, including preceding determiners."""
    chains = []
    current = []
    for i, t in enumerate(tokens):
        if t.get("pos") == "PROPN":
            if not current and i > 0:
                prev = tokens[i - 1]
                if prev.get("pos") == "DET" and prev.get("text", "").lower() in ("the", "a", "an"):
                    current.append(prev["text"])
            current.append(t["text"])
        else:
            if current:
                chains.append(" ".join(current))
                current = []
    if current:
        chains.append(" ".join(current))
    chains.sort(key=len, reverse=True)
    return chains


# ────────────────────────────────────────────────────────────────
# 2. SENTENCE-BERT RELATION MATCHING
# ────────────────────────────────────────────────────────────────

def sbert_match_relation(question: str, top_k: int = 1) -> list[tuple[str, float]]:
    """
    Match a question to the most semantically similar relation using SBERT.
    Returns list of (relation_key, confidence) tuples.
    """
    try:
        from sentence_transformers import util
        model = _get_sbert()
        keys, rel_embs = _get_relation_embeddings()

        q_emb = model.encode(question, convert_to_tensor=True)
        scores = util.cos_sim(q_emb, rel_embs)[0]

        # Get top-k
        top_indices = scores.argsort(descending=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append((keys[idx.item()], float(scores[idx.item()])))
        return results
    except Exception as e:
        logger.error(f"SBERT relation matching error: {e}")
        return []
