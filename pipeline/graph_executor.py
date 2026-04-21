"""
Module 6 — Graph Executor
Executes SPARQL queries against the Wikidata SPARQL endpoint and returns structured results.
Uses requests library with proper User-Agent and rate-limit handling.
"""

import os
import re
import time
import logging
import requests as http_requests

logger = logging.getLogger(__name__)

# Configuration
SPARQL_ENDPOINT = os.getenv("SPARQL_ENDPOINT", "https://query.wikidata.org/sparql")
USER_AGENT = os.getenv("SPARQL_USER_AGENT", "KGQAMovieBot/1.0 (student project; contact@example.com)")
SPARQL_TIMEOUT = int(os.getenv("SPARQL_TIMEOUT", "30"))


def execute_query(query_dict: dict) -> dict:
    """
    Execute a SPARQL query against Wikidata.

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
      "query_type": "SELECT",
      "results": [],
      "raw": None,
      "error": "Timeout / HTTP 429 / SPARQL parse error"
    }
    """
    sparql = query_dict.get("sparql", "")
    query_type = query_dict.get("query_type", "SELECT")
    expected_var = query_dict.get("expected_var", "valueLabel")

    if not sparql:
        return _failure("Empty SPARQL query", query_type)

    try:
        raw = _execute_sparql(sparql)

        if raw is None:
            return _failure("No response from Wikidata", query_type)

        # Parse results based on query type
        if query_type == "ASK":
            boolean_result = parse_ask_result(raw)
            return {
                "success": True,
                "query_type": "ASK",
                "results": [str(boolean_result)],
                "boolean": boolean_result,
                "raw": raw,
                "error": None,
            }
        else:
            results = parse_select_results(raw, expected_var)
            return {
                "success": True,
                "query_type": "SELECT",
                "results": results,
                "raw": raw,
                "error": None,
            }

    except Exception as e:
        logger.error(f"Query execution error: {e}")
        return _failure(str(e), query_type)


def _execute_sparql(sparql: str, retry: bool = True) -> dict:
    """Execute SPARQL query with retry on rate limiting."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/sparql-results+json",
    }

    params = {
        "query": sparql,
    }

    try:
        response = http_requests.get(
            SPARQL_ENDPOINT,
            params=params,
            headers=headers,
            timeout=SPARQL_TIMEOUT,
        )

        # Handle rate limiting
        if response.status_code == 429:
            if retry:
                logger.warning("Rate limited (HTTP 429). Waiting 5s and retrying...")
                time.sleep(5)
                return _execute_sparql(sparql, retry=False)
            else:
                raise Exception("Rate limited (HTTP 429) after retry")

        # Handle server errors
        if response.status_code in (500, 503):
            raise Exception(f"Wikidata server error: HTTP {response.status_code}")

        response.raise_for_status()
        return response.json()

    except http_requests.exceptions.Timeout:
        if retry:
            logger.warning("SPARQL query timeout. Retrying once...")
            time.sleep(2)
            return _execute_sparql(sparql, retry=False)
        raise Exception("SPARQL query timed out")

    except http_requests.exceptions.RequestException as e:
        raise Exception(f"SPARQL request error: {e}")


def parse_select_results(raw: dict, expected_var: str) -> list[str]:
    """
    Extracts list of string values for expected_var from bindings.
    Handles date formatting: if value matches ISO date, extract year only.
    """
    try:
        bindings = raw.get("results", {}).get("bindings", [])

        if not bindings:
            return []

        results = []
        for binding in bindings:
            if expected_var in binding:
                value = binding[expected_var].get("value", "")
                value_type = binding[expected_var].get("type", "literal")

                # Handle date formatting
                if expected_var == "date" or _is_date(value):
                    year = _extract_year_from_date(value)
                    if year:
                        value = year

                # Clean up URIs
                if value_type == "uri" and "wikidata.org" in value:
                    # Try to get the label instead
                    label_var = expected_var.replace("Label", "") + "Label"
                    if label_var in binding:
                        value = binding[label_var].get("value", value)

                if value and value not in results:
                    results.append(value)

        return results

    except Exception as e:
        logger.error(f"Error parsing SELECT results: {e}")
        return []


def parse_ask_result(raw: dict) -> bool:
    """Returns boolean from ASK response."""
    try:
        return raw.get("boolean", False)
    except Exception:
        return False


def _is_date(value: str) -> bool:
    """Check if value looks like an ISO date."""
    return bool(re.match(r'^\d{4}-\d{2}-\d{2}', value))


def _extract_year_from_date(value: str) -> str:
    """Extract year from ISO date string."""
    match = re.match(r'^(\d{4})', value)
    if match:
        return match.group(1)
    return ""


def _failure(error: str, query_type: str = "SELECT") -> dict:
    """Return a failure result dict."""
    return {
        "success": False,
        "query_type": query_type,
        "results": [],
        "raw": None,
        "error": error,
    }
