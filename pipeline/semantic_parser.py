"""
Module 3 — Semantic Parser
Produces a structured SemanticFrame from the question — the canonical internal
representation that drives SPARQL generation.
"""

import json
import os
import re
import logging
from dataclasses import dataclass, field
from typing import Optional, List

from pipeline.semantic_extractor import dep_tree_extract_entity, sbert_match_relation

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@dataclass
class SemanticFrame:
    question_type: str              # From classifier
    intent: str                     # "LOOKUP", "FILTER", "AGGREGATE", "BOOLEAN"
    primary_entity: str             # Main entity text (e.g. "Inception")
    primary_entity_type: str        # "MOVIE", "PERSON", "DIRECTOR", etc.
    secondary_entity: Optional[str] = None     # For multi-hop (e.g. actor name)
    secondary_entity_type: Optional[str] = None
    relation: str = ""              # Wikidata property name key (e.g. "director")
    secondary_relation: Optional[str] = None   # For multi-hop
    temporal_constraint: Optional[str] = None   # e.g. "2010"
    is_multi_hop: bool = False
    raw_question: str = ""
    confidence: float = 0.0


# Load relation map
def _load_relation_map() -> dict:
    """Load the NL-to-relation mapping."""
    path = os.path.join(DATA_DIR, "relation_map.json")
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return data.get("nl_to_relation", data)
    except Exception as e:
        logger.error(f"Failed to load relation map: {e}")
        return {}


# Question type to default relation mapping
TYPE_TO_RELATION = {
    "DIRECTOR": "director",
    "CAST": "cast_member",
    "GENRE": "genre",
    "RELEASE_YEAR": "publication_date",
    "PLOT": "description",
    "AWARD": "award_received",
    "BOX_OFFICE": "box_office",
    "MULTI_HOP": "director",
    "PRODUCER": "producer",
    "COMPOSER": "composer",
    "COUNTRY": "country_of_origin",
    "LANGUAGE": "original_language",
    "DURATION": "duration",
}

# Question type to default intent mapping
TYPE_TO_INTENT = {
    "DIRECTOR": "LOOKUP",
    "CAST": "LOOKUP",
    "GENRE": "LOOKUP",
    "RELEASE_YEAR": "LOOKUP",
    "PLOT": "LOOKUP",
    "AWARD": "BOOLEAN",
    "BOX_OFFICE": "LOOKUP",
    "MULTI_HOP": "FILTER",
    "PRODUCER": "LOOKUP",
    "COMPOSER": "LOOKUP",
    "COUNTRY": "LOOKUP",
    "LANGUAGE": "LOOKUP",
    "DURATION": "LOOKUP",
}


def parse(preprocess_result: dict, classification: dict) -> SemanticFrame:
    """
    Master function. Takes output of preprocess() and classify_question().
    Returns filled SemanticFrame.
    """
    try:
        question_type = classification.get("type", "DIRECTOR")
        confidence = classification.get("confidence", 0.0)
        normalized = preprocess_result.get("normalized", "")

        # Detect multi-hop
        multi_hop = detect_multi_hop(preprocess_result)
        if multi_hop and question_type != "MULTI_HOP":
            question_type = "MULTI_HOP"

        # Determine intent
        intent = _determine_intent(preprocess_result, question_type, normalized)

        # ── PRIMARY: Dep-tree entity extraction (semantic) ──
        tokens = preprocess_result.get("tokens", [])
        dep_result = dep_tree_extract_entity(tokens)
        if dep_result:
            primary_entity, primary_entity_type = dep_result
            logger.info(f"Dep-tree extracted: '{primary_entity}' ({primary_entity_type})")
        else:
            # FALLBACK: Gemini LLM extraction
            from pipeline.llm_fallback import llm_extract_frame
            llm_frame = llm_extract_frame(preprocess_result.get("original", ""))
            if llm_frame and llm_frame.get("primary_entity"):
                primary_entity = llm_frame["primary_entity"]
                primary_entity_type = llm_frame.get("primary_entity_type", "MOVIE")
                logger.info(f"Gemini fallback extracted: '{primary_entity}' ({primary_entity_type})")
            else:
                # Last resort: regex + NER
                primary_entity, primary_entity_type = extract_primary_entity(
                    preprocess_result, question_type
                )
                logger.info(f"Regex last-resort extracted: '{primary_entity}'")

        secondary_entity, secondary_entity_type = _extract_secondary_entity(
            preprocess_result, question_type, primary_entity
        )

        # ── PRIMARY: SBERT relation matching (semantic) ──
        original = preprocess_result.get("original", "")
        sbert_matches = sbert_match_relation(original)
        if sbert_matches and sbert_matches[0][1] > 0.35:
            relation = sbert_matches[0][0]
            logger.info(f"SBERT relation: '{relation}' (score={sbert_matches[0][1]:.3f})")
        else:
            # FALLBACK: Gemini LLM relation extraction
            from pipeline.llm_fallback import llm_extract_frame
            llm_frame = llm_extract_frame(original)
            if llm_frame and llm_frame.get("relation"):
                relation = llm_frame["relation"]
                logger.info(f"Gemini fallback relation: '{relation}'")
            else:
                # Last resort: keyword-based
                relation = _extract_relation(preprocess_result, question_type, normalized)
                logger.info(f"Keyword last-resort relation: '{relation}'")

        # Secondary relation for multi-hop
        secondary_relation = None
        if multi_hop or question_type == "MULTI_HOP":
            secondary_relation = _extract_secondary_relation(
                preprocess_result, question_type, relation, normalized
            )

        # Temporal constraint
        temporal = extract_temporal_constraint(preprocess_result)

        return SemanticFrame(
            question_type=question_type,
            intent=intent,
            primary_entity=primary_entity,
            primary_entity_type=primary_entity_type,
            secondary_entity=secondary_entity,
            secondary_entity_type=secondary_entity_type,
            relation=relation,
            secondary_relation=secondary_relation,
            temporal_constraint=temporal,
            is_multi_hop=multi_hop or question_type == "MULTI_HOP",
            raw_question=preprocess_result.get("original", normalized),
            confidence=confidence,
        )

    except Exception as e:
        logger.error(f"Semantic parsing error: {e}")
        return SemanticFrame(
            question_type=classification.get("type", "DIRECTOR"),
            intent="LOOKUP",
            primary_entity="",
            primary_entity_type="MOVIE",
            raw_question=preprocess_result.get("original", ""),
            confidence=0.0,
        )


def detect_multi_hop(preprocess_result: dict) -> bool:
    """
    Returns True if question contains multiple relational clauses.
    Heuristic: check for relative pronouns (who, that, which) after initial question word,
    or presence of both a MOVIE and a PERSON entity.
    """
    try:
        tokens = preprocess_result.get("tokens", [])
        entities = preprocess_result.get("entities", [])
        normalized = preprocess_result.get("normalized", "")

        # Check for patterns indicating multi-hop
        # 1. "movies/films directed/made by [PERSON]"
        multi_hop_patterns = [
            r"movies?\s+(?:directed|made|by)",
            r"films?\s+(?:directed|made|by)",
            r"(?:directed|made)\s+by",
            r"movies?\s+did\s+\w+\s+(?:direct|make|star|act)",
            r"who\s+starred\s+in\s+.*(?:\'s|s)\s+films?",
            r"what\s+movies?\s+did",
            r"which\s+.*\s+movies?\s+won",
            r"actors?\s+(?:in|from)\s+movies?",
            r"genre.*films?\s+(?:directed|by)",
            r"(?:starred|acted)\s+in\s+.*(?:directed|made)\s+by",
        ]

        for pattern in multi_hop_patterns:
            if re.search(pattern, normalized):
                return True

        # 2. Check for relative pronouns after first word
        if len(tokens) > 2:
            for token in tokens[1:]:
                if token.get("text", "").lower() in ("that", "which") and token.get("dep", "") in ("nsubj", "relcl", "mark"):
                    return True

        # 3. Check for possessive patterns (e.g., "Nolan's films")
        if re.search(r"(?:\'s|s')\s+(?:movies?|films?)", normalized):
            return True

        # 4. Both MOVIE and PERSON entities present can suggest multi-hop
        entity_labels = [e.get("label", "") for e in entities]
        has_movie = "MOVIE" in entity_labels
        has_person = "PERSON" in entity_labels
        if has_movie and has_person:
            return True

        return False
    except Exception:
        return False


def extract_temporal_constraint(preprocess_result: dict) -> Optional[str]:
    """
    Looks for 4-digit year in tokens or DATE entities.
    Returns year string like "2010" or None.
    """
    try:
        # Check entities first
        for ent in preprocess_result.get("entities", []):
            if ent.get("label") == "DATE":
                year_match = re.search(r"\b(19\d{2}|20\d{2})\b", ent.get("text", ""))
                if year_match:
                    return year_match.group(1)

        # Check raw text for 4-digit year
        normalized = preprocess_result.get("normalized", "")
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", normalized)
        if year_match:
            return year_match.group(1)

        # Check for decade patterns like "the 1990s"
        decade_match = re.search(r"\b(19\d{2}|20\d{2})s\b", normalized)
        if decade_match:
            return decade_match.group(1)

        return None
    except Exception:
        return None


def _extract_title_from_question(original: str, normalized: str) -> Optional[str]:
    """
    Extract a movie title from the question using regex patterns.
    Works on the ORIGINAL (cased) question to preserve title capitalization.
    Returns the title string or None.
    """
    # Pattern 1: title after "is/in/of/about" — "What genre is Interstellar?"
    m = re.search(r'\b(?:is|in|of|about|from)\s+([A-Z][\w\s\':!,.-]+?)(?:\?|$)', original.strip())
    if m:
        title = m.group(1).strip().rstrip('?').strip()
        if len(title) > 1 and title.lower() not in _NON_ENTITY_WORDS:
            return title

    # Pattern 2: title after "directed/starred/acted in" — "Who directed The Dark Knight?"
    m = re.search(r'\b(?:directed|starred?\s+in|acted\s+in|made|produced)\s+([A-Z][\w\s\':!,.-]+?)(?:\?|$)', original.strip())
    if m:
        title = m.group(1).strip().rstrip('?').strip()
        if len(title) > 1:
            return title

    # Pattern 3: "did <Title> win/receive/earn" — "Did Parasite win an Oscar?"
    m = re.search(r'\b(?:did|has|does|was|is)\s+([A-Z][\w\s\':!,.-]+?)\s+(?:win|receive|earn|get|have|make)', original.strip())
    if m:
        title = m.group(1).strip()
        if len(title) > 1 and title.lower() not in _NON_ENTITY_WORDS:
            return title

    # Pattern 4: "was <Title> released/made" — "When was The Matrix released?"
    m = re.search(r'\b(?:was|were|is)\s+([A-Z][\w\s\':!,.-]+?)\s+(?:released|made|produced|filmed|set)', original.strip())
    if m:
        title = m.group(1).strip()
        if len(title) > 1:
            return title

    # Pattern 5: "How much did <Title> earn?" — "How much did Titanic earn?"
    m = re.search(r'\b(?:did|does)\s+([A-Z][\w\s\':!,.-]+?)\s+(?:earn|make|gross|cost)', original.strip())
    if m:
        title = m.group(1).strip()
        if len(title) > 1:
            return title

    return None


# Words that should never be extracted as entity names
_NON_ENTITY_WORDS = {
    "movie", "movies", "film", "films", "genre", "genres", "plot", "award", "awards",
    "oscar", "oscars", "emmy", "box office", "director", "cast", "actor", "actors",
    "actress", "the", "a", "an", "what", "who", "when", "where", "which", "how",
    "many", "much", "some", "kind", "type", "year", "date", "release", "budget",
    "did", "does", "was", "is", "are", "were", "has", "have", "do", "what genre",
    "what kind", "who directed", "who starred", "it", "they", "he", "she",
}


def extract_primary_entity(preprocess_result: dict, question_type: str) -> tuple[str, str]:
    """
    Returns (entity_text, entity_type).

    Strategy (priority order):
    0. For multi-hop: regex person extraction first
    1. Regex-based title extraction from original question (preserves case + determiners)
    2. spaCy NER entities (WORK_OF_ART, MOVIE, PERSON)
    3. Proper noun collection from tokens
    4. Noun chunks (filtered)
    """
    entities = preprocess_result.get("entities", [])
    noun_chunks = preprocess_result.get("noun_chunks", [])
    normalized = preprocess_result.get("normalized", "")
    original = preprocess_result.get("original", "")

    # Types where the primary entity is the MOVIE
    movie_primary_types = {"DIRECTOR", "CAST", "GENRE", "RELEASE_YEAR", "PLOT", "AWARD", "BOX_OFFICE",
                            "PRODUCER", "COMPOSER", "COUNTRY", "LANGUAGE", "DURATION"}

    # ── Multi-hop: primary entity is a PERSON ──
    if question_type == "MULTI_HOP":
        person_first_patterns = [
            r"starred\s+in\s+(\w[\w\s]+?)(?:'s|s')",
            r"(?:acted|appeared)\s+in\s+(\w[\w\s]+?)(?:'s|s')",
            r"movies?\s+did\s+(\w[\w\s]+?)\s+(?:direct|make|star|act)",
            r"films?\s+(?:directed|by)\s+(\w[\w\s]+)",
            r"(?:movies?|films?)\s+(?:by|of|from)\s+(\w[\w\s]+?)(?:\?|$)",
            r"(?:^|\s)(\w[\w\s]+?)(?:'s|s')\s+(?:movies?|films?)",
        ]
        for pattern in person_first_patterns:
            match = re.search(pattern, normalized)
            if match:
                person_name = match.group(1).strip()
                if person_name.lower() not in _NON_ENTITY_WORDS:
                    return person_name, "PERSON"

        # NER: PERSON first for multi-hop
        for ent in entities:
            if ent.get("label") == "PERSON":
                return ent["text"], "PERSON"
        for ent in entities:
            if ent.get("label") in ("MOVIE", "WORK_OF_ART"):
                return ent["text"], "MOVIE"

    # ── Single-hop: primary entity is the MOVIE ──
    if question_type in movie_primary_types:
        # Strategy 1: Regex title extraction (most reliable)
        regex_title = _extract_title_from_question(original, normalized)
        if regex_title:
            return regex_title, "MOVIE"

        # Strategy 2: NER MOVIE/WORK_OF_ART entity
        for ent in entities:
            if ent.get("label") in ("MOVIE", "WORK_OF_ART"):
                return ent["text"], "MOVIE"

        # Strategy 3: Collect contiguous proper nouns from tokens (preserves "The Matrix")
        propn_spans = _collect_proper_noun_spans(preprocess_result)
        if propn_spans:
            return propn_spans[0], "MOVIE"

        # Strategy 4: NER PERSON — only if no movie found (edge case: person-as-subject)
        for ent in entities:
            if ent.get("label") == "PERSON":
                return ent["text"], "MOVIE"

    # ── Generic fallback ──
    # Try regex title
    regex_title = _extract_title_from_question(original, normalized)
    if regex_title:
        return regex_title, "MOVIE"

    # Try NER
    for ent in entities:
        if ent.get("label") in ("MOVIE", "WORK_OF_ART"):
            return ent["text"], "MOVIE"
    for ent in entities:
        if ent.get("label") == "PERSON":
            return ent["text"], "PERSON"

    # Proper noun spans
    propn_spans = _collect_proper_noun_spans(preprocess_result)
    if propn_spans:
        return propn_spans[0], "MOVIE"

    # Noun chunks (filtered)
    for chunk in noun_chunks:
        if chunk.lower() not in _NON_ENTITY_WORDS and len(chunk) > 1:
            return chunk, "MOVIE"

    return "", "MOVIE"


def _collect_proper_noun_spans(preprocess_result: dict) -> list[str]:
    """
    Collect contiguous proper noun spans from tokens.
    Includes preceding 'The/A' determiners to preserve titles like 'The Matrix'.
    Returns list of entity strings sorted by length (longest first).
    """
    tokens = preprocess_result.get("tokens", [])
    spans = []
    current = []
    include_det = False

    for i, t in enumerate(tokens):
        pos = t.get("pos", "")
        text = t.get("text", "")
        dep = t.get("dep", "")

        if pos == "PROPN":
            # Check if previous token is a determiner we should include
            if not current and i > 0:
                prev = tokens[i - 1]
                if prev.get("pos") == "DET" and prev.get("text", "").lower() in ("the", "a", "an"):
                    current.append(prev["text"])
            current.append(text)
        else:
            if current:
                span_text = " ".join(current)
                if span_text.lower() not in _NON_ENTITY_WORDS and len(span_text) > 1:
                    spans.append(span_text)
                current = []

    if current:
        span_text = " ".join(current)
        if span_text.lower() not in _NON_ENTITY_WORDS and len(span_text) > 1:
            spans.append(span_text)

    # Sort longest first (longer spans are more likely to be full titles)
    spans.sort(key=len, reverse=True)
    return spans


def _extract_secondary_entity(
    preprocess_result: dict, question_type: str, primary_entity: str
) -> tuple[Optional[str], Optional[str]]:
    """Extract secondary entity for multi-hop questions."""
    entities = preprocess_result.get("entities", [])

    if question_type != "MULTI_HOP" and not detect_multi_hop(preprocess_result):
        return None, None

    # Look for a second entity that is different from the primary
    for ent in entities:
        if ent["text"] != primary_entity:
            return ent["text"], ent.get("label", "MOVIE")

    return None, None


def _determine_intent(preprocess_result: dict, question_type: str, normalized: str) -> str:
    """Determine the query intent."""
    # Check for boolean patterns
    boolean_patterns = [
        r"^did\s+", r"^does\s+", r"^is\s+", r"^was\s+",
        r"^has\s+", r"^have\s+", r"^are\s+", r"^were\s+",
    ]
    for pattern in boolean_patterns:
        if re.match(pattern, normalized):
            if question_type == "AWARD":
                return "BOOLEAN"

    # Check for aggregate patterns
    aggregate_patterns = [r"how many", r"count", r"number of", r"total"]
    for pattern in aggregate_patterns:
        if re.search(pattern, normalized):
            return "AGGREGATE"

    # Check for filter patterns (multi-hop)
    if question_type == "MULTI_HOP":
        return "FILTER"

    # Check for filter patterns in non-multi-hop
    filter_patterns = [r"movies?\s+(?:by|from|of)", r"films?\s+(?:by|from|of)"]
    for pattern in filter_patterns:
        if re.search(pattern, normalized):
            return "FILTER"

    return TYPE_TO_INTENT.get(question_type, "LOOKUP")


def _extract_relation(preprocess_result: dict, question_type: str, normalized: str) -> str:
    """Extract the canonical relation key from the question."""
    relation_map = _load_relation_map()

    # Try to match NL phrases in the question
    # Sort by length (longest match first)
    sorted_phrases = sorted(relation_map.keys(), key=len, reverse=True)
    for phrase in sorted_phrases:
        if phrase in normalized:
            return relation_map[phrase]

    # Fall back to question type default
    return TYPE_TO_RELATION.get(question_type, "director")


def _extract_secondary_relation(
    preprocess_result: dict, question_type: str, primary_relation: str, normalized: str
) -> Optional[str]:
    """Extract secondary relation for multi-hop queries."""
    relation_map = _load_relation_map()

    # Look for a second relation mention
    sorted_phrases = sorted(relation_map.keys(), key=len, reverse=True)
    found_relations = []
    for phrase in sorted_phrases:
        if phrase in normalized:
            rel = relation_map[phrase]
            if rel not in found_relations:
                found_relations.append(rel)

    # If we found more than one relation, the second one is the secondary
    if len(found_relations) >= 2:
        for rel in found_relations:
            if rel != primary_relation:
                return rel

    # Common multi-hop secondary relations
    if "cast" in normalized or "star" in normalized or "act" in normalized:
        if primary_relation != "cast_member":
            return "cast_member"

    if "direct" in normalized:
        if primary_relation != "director":
            return "director"

    if "genre" in normalized:
        if primary_relation != "genre":
            return "genre"

    if "award" in normalized or "oscar" in normalized or "won" in normalized:
        if primary_relation != "award_received":
            return "award_received"

    return None
