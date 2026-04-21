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
    """Apply disambiguation strategy. Returns best candidate."""
    if not candidates:
        return {}

    if len(candidates) == 1:
        return candidates[0]

    # Strategy 1: Exact label match
    for candidate in candidates:
        if candidate.get("label", "").lower() == candidates[0].get("label", "").lower():
            pass  # Continue with other strategies

    # Strategy 2: Movie entity — prefer "film" or "movie" in description
    if entity_type in ("MOVIE", "WORK_OF_ART", ""):
        for candidate in candidates:
            desc = candidate.get("description", "").lower()
            if "film" in desc or "movie" in desc:
                # Strategy 4: Year hint match
                if year_hint and year_hint in desc:
                    return candidate

        # Try without year constraint
        for candidate in candidates:
            desc = candidate.get("description", "").lower()
            if "film" in desc or "movie" in desc:
                return candidate

    # Strategy 3: Person entity — prefer relevant descriptions
    if entity_type == "PERSON":
        person_keywords = ["director", "actor", "actress", "filmmaker", "screenwriter", "producer"]
        for candidate in candidates:
            desc = candidate.get("description", "").lower()
            if any(kw in desc for kw in person_keywords):
                return candidate

    # Strategy 4: Year hint match (general)
    if year_hint:
        for candidate in candidates:
            desc = candidate.get("description", "").lower()
            if year_hint in desc:
                return candidate

    # Strategy 5: Fallback — first result
    return candidates[0]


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
