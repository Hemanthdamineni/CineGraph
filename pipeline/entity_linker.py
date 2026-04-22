"""
Module 4 — Entity Linker
Maps entity text strings (e.g. "Inception") to Wikidata QIDs (e.g. "Q25188").
Uses Wikidata Entity Search API with disambiguation and in-memory caching.
"""

import os
import logging
import requests
import time

logger = logging.getLogger(__name__)

# Wikidata API endpoint
WIKIDATA_API = os.getenv("WIKIDATA_ENTITY_SEARCH", "https://www.wikidata.org/w/api.php")
USER_AGENT = os.getenv("SPARQL_USER_AGENT", "KGQAMovieBot/1.0 (student project; contact@example.com)")

# In-memory cache
_cache: dict[str, dict] = {}


def link_entity(entity_text: str, entity_type: str = "", year_hint: str = "") -> dict:
    """
    Returns:
    {
        "qid": "Q25188",
        "label": "Inception",
        "description": "2010 film directed by Christopher Nolan",
        "found": True
    }
    Returns {"found": False, "qid": None, "label": None, "description": None} if nothing found.
    """
    try:
        if not entity_text or not entity_text.strip():
            return _not_found()

        # Check cache
        cache_key = f"{entity_text.lower()}|{entity_type}|{year_hint}"
        if cache_key in _cache:
            return _cache[cache_key]

        # Search Wikidata
        candidates = search_wikidata(entity_text)

        if not candidates:
            result = _not_found()
            _cache[cache_key] = result
            return result

        # Disambiguate
        best = disambiguate(candidates, entity_type, year_hint)

        result = {
            "qid": best.get("id"),
            "label": best.get("label", entity_text),
            "description": best.get("description", ""),
            "found": True,
        }

        _cache[cache_key] = result
        return result

    except Exception as e:
        logger.error(f"Entity linking error for '{entity_text}': {e}")
        return _not_found()


def search_wikidata(entity_text: str, limit: int = 5) -> list[dict]:
    """Raw API call, returns list of candidate dicts."""
    try:
        params = {
            "action": "wbsearchentities",
            "search": entity_text,
            "language": "en",
            "type": "item",
            "limit": limit,
            "format": "json",
        }

        headers = {
            "User-Agent": USER_AGENT,
        }

        response = requests.get(WIKIDATA_API, params=params, headers=headers, timeout=10)
        response.raise_for_status()

        data = response.json()
        return data.get("search", [])

    except requests.exceptions.Timeout:
        logger.error(f"Wikidata search timeout for '{entity_text}'")
        return []
    except requests.exceptions.RequestException as e:
        logger.error(f"Wikidata search error for '{entity_text}': {e}")
        return []
    except Exception as e:
        logger.error(f"Unexpected error in search_wikidata: {e}")
        return []


def disambiguate(candidates: list[dict], entity_type: str, year_hint: str) -> dict:
    """
    Apply scoring-based disambiguation. Returns best candidate.
    Strongly prefers film/movie descriptions when entity_type is MOVIE.
    """
    if not candidates:
        return {}

    if len(candidates) == 1:
        return candidates[0]

    # Score each candidate
    scored = []
    for c in candidates:
        score = 0
        desc = c.get("description", "").lower()
        label = c.get("label", "").lower()

        # Film/movie in description (strong signal)
        if "film" in desc or "movie" in desc:
            score += 10

        # Year hint match
        if year_hint and year_hint in desc:
            score += 5

        # Exact label match to search term
        if label == candidates[0].get("label", "").lower():
            score += 3

        # Person-related descriptions for person entity type
        if entity_type == "PERSON":
            person_kw = ["director", "actor", "actress", "filmmaker", "screenwriter", "producer"]
            if any(kw in desc for kw in person_kw):
                score += 10

        # Penalty: if we're looking for a MOVIE but description has NO film reference
        if entity_type in ("MOVIE", "WORK_OF_ART", ""):
            if "film" not in desc and "movie" not in desc and "television" not in desc:
                # Only penalize if other candidates DO have film references
                score -= 2

        scored.append((score, c))

    # Sort by score descending, pick highest
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def _not_found() -> dict:
    """Return a not-found result."""
    return {
        "qid": None,
        "label": None,
        "description": None,
        "found": False,
    }


def clear_cache():
    """Clear the entity cache."""
    global _cache
    _cache = {}
