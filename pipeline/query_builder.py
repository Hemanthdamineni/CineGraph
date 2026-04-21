"""
Module 5 — Query Builder
Converts a SemanticFrame + linked entity QIDs into a valid SPARQL query string.
"""

import json
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Standard Wikidata SPARQL prefix block
SPARQL_PREFIX = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX bd: <http://www.bigdata.com/rdf#>
"""

# Wikidata property IDs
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
    "duration": "P2047",
    "based_on": "P144",
    "part_of_series": "P179",
    "distributor": "P750",
    "production_company": "P272",
    "main_subject": "P921",
    "narrative_location": "P840",
    "description": "P921",
}

# Q11424 = film (class) in Wikidata
FILM_CLASS_QID = "Q11424"


def build_query(frame, entity_qids: dict) -> dict:
    """
    Build a SPARQL query from the SemanticFrame and linked entity QIDs.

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
    try:
        template_name = select_template(frame)
        sparql = fill_template(template_name, frame, entity_qids)

        # Determine query type and expected variable
        query_type = "ASK" if "ASK" in sparql.split("WHERE")[0].upper() else "SELECT"
        expected_var = _get_expected_var(template_name)

        return {
            "sparql": sparql,
            "query_type": query_type,
            "expected_var": expected_var,
            "template_used": template_name,
        }

    except Exception as e:
        logger.error(f"Query building error: {e}")
        return {
            "sparql": "",
            "query_type": "SELECT",
            "expected_var": "valueLabel",
            "template_used": "ERROR",
        }


def select_template(frame) -> str:
    """Returns template name based on frame attributes."""
    question_type = frame.question_type
    intent = frame.intent
    is_multi_hop = frame.is_multi_hop

    # Multi-hop with temporal constraint
    if is_multi_hop and frame.temporal_constraint:
        return "MULTI_HOP_TEMPORAL"

    # Multi-hop patterns
    if is_multi_hop or question_type == "MULTI_HOP":
        if frame.secondary_relation == "cast_member":
            return "MULTI_HOP_ACTOR"
        if frame.secondary_relation == "award_received":
            return "MULTI_HOP_AWARD"
        if frame.secondary_relation == "genre":
            return "MULTI_HOP_GENRE"
        # Default multi-hop: filter movies by person
        return "SINGLE_HOP_FILTER"

    # Boolean (award questions starting with did/has/does)
    if intent == "BOOLEAN" and question_type == "AWARD":
        return "BOOLEAN"

    # Release year
    if question_type == "RELEASE_YEAR":
        return "RELEASE_YEAR"

    # Genre
    if question_type == "GENRE":
        return "GENRE"

    # Filter (movies by person)
    if intent == "FILTER":
        return "SINGLE_HOP_FILTER"

    # Default: single-hop lookup
    return "SINGLE_HOP_LOOKUP"


def fill_template(template_name: str, frame, entity_qids: dict) -> str:
    """Substitutes QIDs and property IDs into template string."""
    primary = entity_qids.get("primary", {}) or {}
    secondary = entity_qids.get("secondary", {}) or {}

    primary_qid = primary.get("qid", "Q0")
    secondary_qid = secondary.get("qid", "Q0") if secondary else None

    relation = frame.relation or "director"
    property_id = PROPERTY_MAP.get(relation, "P57")

    secondary_relation = frame.secondary_relation
    secondary_property_id = PROPERTY_MAP.get(secondary_relation, "P161") if secondary_relation else None

    if template_name == "SINGLE_HOP_LOOKUP":
        return _template_single_hop_lookup(primary_qid, property_id)

    elif template_name == "SINGLE_HOP_FILTER":
        # For filter queries, we need a person QID and a property
        person_qid = primary_qid
        return _template_single_hop_filter(person_qid, property_id)

    elif template_name == "BOOLEAN":
        return _template_boolean(primary_qid, property_id)

    elif template_name == "MULTI_HOP_ACTOR":
        director_qid = primary_qid
        return _template_multi_hop_actor(director_qid)

    elif template_name == "MULTI_HOP_AWARD":
        person_qid = primary_qid
        return _template_multi_hop_award(person_qid, property_id)

    elif template_name == "MULTI_HOP_GENRE":
        person_qid = primary_qid
        return _template_multi_hop_genre(person_qid, property_id)

    elif template_name == "RELEASE_YEAR":
        return _template_release_year(primary_qid)

    elif template_name == "GENRE":
        return _template_genre(primary_qid)

    elif template_name == "MULTI_HOP_TEMPORAL":
        actor_qid = primary_qid
        year = frame.temporal_constraint or "2010"
        return _template_multi_hop_temporal(actor_qid, year)

    else:
        # Fallback to single-hop lookup
        return _template_single_hop_lookup(primary_qid, property_id)


def _template_single_hop_lookup(movie_qid: str, property_id: str) -> str:
    """Template 1: Single-hop LOOKUP (get property of movie)"""
    return f"""{SPARQL_PREFIX}
SELECT ?valueLabel WHERE {{
  wd:{movie_qid} wdt:{property_id} ?value .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT 10"""


def _template_single_hop_filter(person_qid: str, property_id: str) -> str:
    """Template 2: Single-hop FILTER (get movies by person)"""
    return f"""{SPARQL_PREFIX}
SELECT ?movieLabel WHERE {{
  ?movie wdt:P31 wd:{FILM_CLASS_QID} .
  ?movie wdt:{property_id} wd:{person_qid} .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT 20"""


def _template_boolean(movie_qid: str, property_id: str) -> str:
    """Template 3: Boolean (did movie win award)"""
    return f"""{SPARQL_PREFIX}
ASK {{
  wd:{movie_qid} wdt:{property_id} ?award .
}}"""


def _template_multi_hop_actor(director_qid: str) -> str:
    """Template 4: Multi-hop (actors in movies directed by X)"""
    return f"""{SPARQL_PREFIX}
SELECT DISTINCT ?actorLabel WHERE {{
  ?movie wdt:P31 wd:{FILM_CLASS_QID} .
  ?movie wdt:P57 wd:{director_qid} .
  ?movie wdt:P161 ?actor .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT 20"""


def _template_multi_hop_award(person_qid: str, property_id: str) -> str:
    """Multi-hop: movies by person that won awards"""
    return f"""{SPARQL_PREFIX}
SELECT DISTINCT ?movieLabel WHERE {{
  ?movie wdt:P31 wd:{FILM_CLASS_QID} .
  ?movie wdt:{property_id} wd:{person_qid} .
  ?movie wdt:P166 ?award .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT 20"""


def _template_multi_hop_genre(person_qid: str, property_id: str) -> str:
    """Multi-hop: genres of movies by person"""
    return f"""{SPARQL_PREFIX}
SELECT DISTINCT ?genreLabel WHERE {{
  ?movie wdt:P31 wd:{FILM_CLASS_QID} .
  ?movie wdt:{property_id} wd:{person_qid} .
  ?movie wdt:P136 ?genre .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT 20"""


def _template_release_year(movie_qid: str) -> str:
    """Template 5: Release year lookup"""
    return f"""{SPARQL_PREFIX}
SELECT ?date WHERE {{
  wd:{movie_qid} wdt:P577 ?date .
}}
LIMIT 1"""


def _template_genre(movie_qid: str) -> str:
    """Template 6: Genre lookup"""
    return f"""{SPARQL_PREFIX}
SELECT ?genreLabel WHERE {{
  wd:{movie_qid} wdt:P136 ?genre .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""


def _template_multi_hop_temporal(actor_qid: str, year: str) -> str:
    """Template 7: Multi-hop with temporal constraint"""
    return f"""{SPARQL_PREFIX}
SELECT DISTINCT ?movieLabel WHERE {{
  ?movie wdt:P31 wd:{FILM_CLASS_QID} .
  ?movie wdt:P161 wd:{actor_qid} .
  ?movie wdt:P577 ?date .
  FILTER(YEAR(?date) = {year})
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT 10"""


def _get_expected_var(template_name: str) -> str:
    """Return the expected SPARQL variable name for a template."""
    var_map = {
        "SINGLE_HOP_LOOKUP": "valueLabel",
        "SINGLE_HOP_FILTER": "movieLabel",
        "BOOLEAN": "boolean",
        "MULTI_HOP_ACTOR": "actorLabel",
        "MULTI_HOP_AWARD": "movieLabel",
        "MULTI_HOP_GENRE": "genreLabel",
        "RELEASE_YEAR": "date",
        "GENRE": "genreLabel",
        "MULTI_HOP_TEMPORAL": "movieLabel",
    }
    return var_map.get(template_name, "valueLabel")
