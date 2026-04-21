"""
Tests for Module 4 — Entity Linker
Tests entity resolution against live Wikidata API.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from pipeline.entity_linker import link_entity, search_wikidata, disambiguate, clear_cache


class TestLinkEntity:
    """Test entity linking against Wikidata."""

    def setup_method(self):
        """Clear cache before each test."""
        clear_cache()

    @pytest.mark.skipif(
        os.getenv("SKIP_NETWORK_TESTS", "false").lower() == "true",
        reason="Skipping network tests",
    )
    def test_link_inception(self):
        result = link_entity("Inception", "MOVIE")
        assert result["found"] is True
        assert result["qid"] == "Q25188"

    @pytest.mark.skipif(
        os.getenv("SKIP_NETWORK_TESTS", "false").lower() == "true",
        reason="Skipping network tests",
    )
    def test_link_christopher_nolan(self):
        result = link_entity("Christopher Nolan", "PERSON")
        assert result["found"] is True
        assert result["qid"] == "Q25191"

    @pytest.mark.skipif(
        os.getenv("SKIP_NETWORK_TESTS", "false").lower() == "true",
        reason="Skipping network tests",
    )
    def test_link_the_dark_knight(self):
        result = link_entity("The Dark Knight", "MOVIE")
        assert result["found"] is True
        assert result["qid"] is not None

    def test_link_empty_string(self):
        result = link_entity("", "MOVIE")
        assert result["found"] is False
        assert result["qid"] is None

    def test_link_nonsense(self):
        result = link_entity("xyzzyplugh12345", "MOVIE")
        # May or may not find something, but should not crash
        assert isinstance(result, dict)
        assert "found" in result

    def test_caching(self):
        """Test that caching works (second call uses cache)."""
        result1 = link_entity("Inception", "MOVIE")
        result2 = link_entity("Inception", "MOVIE")
        assert result1 == result2


class TestSearchWikidata:
    """Test raw Wikidata search."""

    @pytest.mark.skipif(
        os.getenv("SKIP_NETWORK_TESTS", "false").lower() == "true",
        reason="Skipping network tests",
    )
    def test_search_returns_list(self):
        results = search_wikidata("Inception")
        assert isinstance(results, list)
        assert len(results) > 0

    @pytest.mark.skipif(
        os.getenv("SKIP_NETWORK_TESTS", "false").lower() == "true",
        reason="Skipping network tests",
    )
    def test_search_result_has_id(self):
        results = search_wikidata("Inception")
        assert "id" in results[0]


class TestDisambiguate:
    """Test disambiguation logic."""

    def test_prefer_film_description(self):
        candidates = [
            {"id": "Q1", "label": "Inception", "description": "concept in psychology"},
            {"id": "Q25188", "label": "Inception", "description": "2010 film directed by Christopher Nolan"},
        ]
        best = disambiguate(candidates, "MOVIE", "")
        assert best["id"] == "Q25188"

    def test_year_hint(self):
        candidates = [
            {"id": "Q1", "label": "Batman", "description": "1966 film"},
            {"id": "Q2", "label": "Batman", "description": "2008 film by Christopher Nolan"},
        ]
        best = disambiguate(candidates, "MOVIE", "2008")
        assert best["id"] == "Q2"

    def test_person_preference(self):
        candidates = [
            {"id": "Q1", "label": "Nolan", "description": "city in Texas"},
            {"id": "Q25191", "label": "Christopher Nolan", "description": "British-American filmmaker and director"},
        ]
        best = disambiguate(candidates, "PERSON", "")
        assert best["id"] == "Q25191"
