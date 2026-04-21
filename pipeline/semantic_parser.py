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

        # Extract entities
        primary_entity, primary_entity_type = extract_primary_entity(
            preprocess_result, question_type
        )
        secondary_entity, secondary_entity_type = _extract_secondary_entity(
            preprocess_result, question_type, primary_entity
        )

        # Extract relation
        relation = _extract_relation(preprocess_result, question_type, normalized)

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
    entities = preprocess_result.get("entities", [])
    noun_chunks = preprocess_result.get("noun_chunks", [])
    normalized = preprocess_result.get("normalized", "")

    # Types where the primary entity is the MOVIE
    movie_primary_types = {"DIRECTOR", "CAST", "GENRE", "RELEASE_YEAR", "PLOT", "AWARD", "BOX_OFFICE"}

    # For multi-hop, primary entity is often a PERSON
    if question_type == "MULTI_HOP":
        # Check if it's a "what movies did X do" pattern
        person_first_patterns = [
            r"movies?\s+did\s+(\w[\w\s]+?)\s+(?:direct|make|star|act)",
            r"films?\s+(?:directed|by)\s+(\w[\w\s]+)",
            r"(\w[\w\s]+?)(?:'s|s')\s+(?:movies?|films?)",
        ]
        for pattern in person_first_patterns:
            match = re.search(pattern, normalized)
            if match:
                person_name = match.group(1).strip()
                return person_name, "PERSON"

        # Look for PERSON entity first for multi-hop
        for ent in entities:
            if ent.get("label") == "PERSON":
                return ent["text"], "PERSON"

        # Then look for movie
        for ent in entities:
            if ent.get("label") in ("MOVIE", "WORK_OF_ART"):
                return ent["text"], "MOVIE"

    if question_type in movie_primary_types:
        # Look for MOVIE entity first
        for ent in entities:
            if ent.get("label") in ("MOVIE", "WORK_OF_ART"):
                return ent["text"], "MOVIE"

        # Then look for PERSON (might be asking about a person in director/cast context)
        for ent in entities:
            if ent.get("label") == "PERSON":
                # If asking "Who directed..." the person isn't the primary entity
                # But if asking "movies by Nolan", the person IS the entity
                if question_type in ("DIRECTOR", "CAST", "GENRE", "RELEASE_YEAR", "PLOT", "AWARD", "BOX_OFFICE"):
                    return ent["text"], "MOVIE"  # Treat as movie name for lookup
                return ent["text"], "PERSON"

    # Fallback: use noun chunks
    if noun_chunks:
        # Filter out common non-entity chunks
        skip_words = {"movie", "movies", "film", "films", "genre", "plot", "award", "awards",
                      "oscar", "oscars", "box office", "director", "cast", "actor", "actors",
                      "the", "a", "an", "what", "who", "when", "where", "which", "how"}
        for chunk in noun_chunks:
            if chunk.lower() not in skip_words and len(chunk) > 1:
                # Determine type from context
                entity_type = "MOVIE"
                return chunk, entity_type

    # Last resort: try to extract proper nouns from tokens
    proper_nouns = []
    for token in preprocess_result.get("tokens", []):
        if token.get("pos") == "PROPN":
            proper_nouns.append(token.get("text", ""))

    if proper_nouns:
        entity_text = " ".join(proper_nouns)
        return entity_text, "MOVIE"

    return "", "MOVIE"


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
