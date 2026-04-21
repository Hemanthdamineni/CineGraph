"""
Module 7 — NLG (Natural Language Generation)
Converts raw SPARQL results into natural-sounding English answers using templates.
"""

import json
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TEMPLATES_PATH = os.path.join(DATA_DIR, "templates.json")

# Cache loaded templates
_templates: Optional[dict] = None


def _load_templates() -> dict:
    """Load NLG templates from data/templates.json."""
    global _templates
    if _templates is not None:
        return _templates
    try:
        with open(TEMPLATES_PATH, "r") as f:
            _templates = json.load(f)
        return _templates
    except Exception as e:
        logger.error(f"Failed to load templates: {e}")
        _templates = {}
        return _templates


def generate_answer(frame, execution_result: dict, entity_labels: dict) -> dict:
    """
    Generate a natural language answer from SPARQL results.

    entity_labels = {"primary": "Inception", "secondary": "Christopher Nolan"}

    Returns:
    {
      "answer": "Inception was directed by Christopher Nolan.",
      "template_used": "DIRECTOR_single",
      "result_count": 1
    }
    """
    try:
        templates = _load_templates()

        results = execution_result.get("results", [])
        is_boolean = execution_result.get("query_type") == "ASK"
        boolean_value = execution_result.get("boolean", False)
        success = execution_result.get("success", False)

        # Get entity labels for template filling
        movie_label = entity_labels.get("primary", frame.primary_entity or "the movie")
        secondary_label = entity_labels.get("secondary", "")

        # Handle errors
        if not success:
            error_msg = execution_result.get("error", "Unknown error")
            if "not found" in error_msg.lower() or "couldn't find" in error_msg.lower():
                answer = f"I couldn't find {movie_label} in the knowledge graph."
            elif "timed out" in error_msg.lower() or "timeout" in error_msg.lower():
                answer = "The knowledge graph query timed out. Please try again."
            else:
                answer = f"I encountered an error while searching the knowledge graph: {error_msg}"

            return {
                "answer": answer,
                "template_used": "ERROR",
                "result_count": 0,
            }

        # Select template key
        template_key = select_template_key(frame, results, is_boolean)

        # Get template string
        template_str = templates.get(template_key, "")

        # Fallback to DEFAULT if template not found
        if not template_str:
            if is_boolean:
                template_key = f"BOOLEAN_{'true' if boolean_value else 'false'}"
                template_str = templates.get(template_key, "")
            elif len(results) == 0:
                template_str = templates.get("DEFAULT_empty", "I could not find an answer to that question.")
            elif len(results) == 1:
                template_str = templates.get("DEFAULT_single", "The answer is: {value}.")
            else:
                template_str = templates.get("DEFAULT_multi", "Found the following results: {value_list}.")

        # Format the answer
        if is_boolean:
            answer = template_str.format(
                movie=movie_label,
                value=str(boolean_value),
            )
        elif len(results) == 0:
            answer = template_str.format(movie=movie_label)
        elif len(results) == 1:
            answer = template_str.format(
                movie=movie_label,
                value=results[0],
                value_list=results[0],
            )
        else:
            value_list = format_list(results)
            answer = template_str.format(
                movie=movie_label,
                value=results[0],
                value_list=value_list,
            )

        # Add low confidence disclaimer
        if hasattr(frame, 'confidence') and frame.confidence < 0.4:
            answer += " (Note: question type was uncertain)"

        return {
            "answer": answer,
            "template_used": template_key,
            "result_count": len(results),
        }

    except Exception as e:
        logger.error(f"NLG error: {e}")
        return {
            "answer": "I could not generate an answer. Please try rephrasing your question.",
            "template_used": "ERROR",
            "result_count": 0,
        }


def format_list(values: list[str], max_items: int = 10) -> str:
    """
    Formats a list for display.
    ['A','B','C'] → 'A, B, and C'
    If >max_items: show first max_items then '... and N more'
    """
    if not values:
        return ""

    if len(values) == 1:
        return values[0]

    if len(values) == 2:
        return f"{values[0]} and {values[1]}"

    if len(values) <= max_items:
        return ", ".join(values[:-1]) + f", and {values[-1]}"

    # More than max_items
    shown = values[:max_items]
    remaining = len(values) - max_items
    return ", ".join(shown) + f", ... and {remaining} more"


def select_template_key(frame, results: list, is_boolean: bool) -> str:
    """Returns the right key for templates.json."""
    question_type = frame.question_type

    # Boolean questions
    if is_boolean:
        # For award questions
        if question_type == "AWARD":
            if results and results[0].lower() == "true":
                return "AWARD_true"
            else:
                return "AWARD_false"
        # General boolean
        if results and results[0].lower() == "true":
            return "BOOLEAN_true"
        return "BOOLEAN_false"

    # Multi-hop / filter
    if frame.is_multi_hop or question_type == "MULTI_HOP":
        if frame.intent == "FILTER":
            if len(results) == 0:
                return "FILTER_empty"
            elif len(results) == 1:
                return "FILTER_single"
            else:
                return "FILTER_multi"
        if len(results) == 0:
            return "MULTI_HOP_empty"
        elif len(results) == 1:
            return "MULTI_HOP_single"
        else:
            return "MULTI_HOP_multi"

    # Standard question types
    if len(results) == 0:
        key = f"{question_type}_empty"
        return key

    if len(results) == 1:
        key = f"{question_type}_single"
        return key

    key = f"{question_type}_multi"
    return key
