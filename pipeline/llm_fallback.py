"""
Vertex AI LLM Fallback — Structured extraction via Vertex AI Gemini.
Uses google.genai SDK with vertexai=True. Always Vertex AI, no other mode.
Activated when dep-tree/SBERT confidence is low.
"""

import os
import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_client = None


def _init_client():
    """Lazy-init the Vertex AI Gemini client."""
    global _client
    if _client is not None:
        return _client

    api_key = os.environ.get("GOOGLE_CLOUD_API_KEY", "")
    if not api_key:
        logger.warning("GOOGLE_CLOUD_API_KEY not set — Vertex AI LLM disabled")
        return None

    try:
        from google import genai
        _client = genai.Client(
            vertexai=True,
            api_key=api_key,
        )
        model_id = os.environ.get("MODEL_ID", "gemini-2.5-flash-lite")
        logger.info(f"Vertex AI Gemini initialized (model={model_id})")
        return _client
    except Exception as e:
        logger.error(f"Failed to init Vertex AI: {e}")
        return None


def _get_model_id() -> str:
    return os.environ.get("MODEL_ID", "gemini-2.5-flash-lite")


def llm_classify(question: str) -> Optional[dict]:
    """
    Use Vertex AI Gemini to classify a movie question.
    Returns {"type": "DIRECTOR", "confidence": 0.95} or None on failure.
    """
    client = _init_client()
    if not client:
        return None

    prompt = f"""You are a movie question classifier. Classify this question into exactly ONE type:
DIRECTOR, CAST, GENRE, RELEASE_YEAR, PLOT, AWARD, BOX_OFFICE, MULTI_HOP, PRODUCER, COMPOSER, COUNTRY, LANGUAGE, DURATION

Rules:
- MULTI_HOP: questions about multiple movies by a person, or combining two relations
- DIRECTOR/CAST/GENRE etc: simple single-movie lookup
- PRODUCER: who produced
- COMPOSER: music/score/soundtrack
- COUNTRY: country of origin
- LANGUAGE: what language
- DURATION: how long/runtime

Question: "{question}"

Respond with ONLY valid JSON: {{"type": "CATEGORY", "confidence": 0.95}}"""

    try:
        response = client.models.generate_content(
            model=_get_model_id(),
            contents=prompt
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        result = json.loads(text)
        return {"type": result.get("type", "DIRECTOR"), "confidence": float(result.get("confidence", 0.8))}
    except Exception as e:
        logger.error(f"Vertex AI classification error: {e}")
        return None


def llm_extract_frame(question: str) -> Optional[dict]:
    """
    Use Vertex AI Gemini for structured entity/relation extraction.
    Fallback when dep-tree + SBERT fail.
    """
    client = _init_client()
    if not client:
        return None

    prompt = f"""You are a movie knowledge graph question parser. Extract structured information.

Question: "{question}"

Respond with ONLY valid JSON:
{{
  "primary_entity": "exact movie or person name",
  "primary_entity_type": "MOVIE" or "PERSON",
  "relation": one of ["director","cast_member","genre","publication_date","award_received","box_office","producer","composer","original_language","country_of_origin","duration","description"],
  "secondary_entity": "second entity if multi-hop, else null",
  "temporal_constraint": "year if mentioned, else null",
  "is_multi_hop": true/false
}}"""

    try:
        response = client.models.generate_content(
            model=_get_model_id(),
            contents=prompt
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)
    except Exception as e:
        logger.error(f"Vertex AI extraction error: {e}")
        return None
