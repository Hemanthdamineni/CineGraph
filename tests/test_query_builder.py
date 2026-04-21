"""
Tests for Module 5 — Query Builder
Tests SPARQL query generation for correctness.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from pipeline.query_builder import build_query, select_template, PROPERTY_MAP
from pipeline.semantic_parser import SemanticFrame


class TestBuildQuery:
    """Test SPARQL query construction."""

    def _make_frame(self, **kwargs):
        """Helper to create SemanticFrame with defaults."""
        defaults = {
            "question_type": "DIRECTOR",
            "intent": "LOOKUP",
            "primary_entity": "Inception",
            "primary_entity_type": "MOVIE",
            "relation": "director",
            "raw_question": "Who directed Inception?",
        }
        defaults.update(kwargs)
        return SemanticFrame(**defaults)

    def test_single_hop_lookup_has_select(self):
        frame = self._make_frame()
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "SELECT" in result["sparql"]
        assert result["query_type"] == "SELECT"

    def test_single_hop_lookup_has_correct_qid(self):
        frame = self._make_frame()
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "Q25188" in result["sparql"]

    def test_single_hop_lookup_has_correct_property(self):
        frame = self._make_frame(relation="director")
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "P57" in result["sparql"]

    def test_cast_query_has_correct_property(self):
        frame = self._make_frame(question_type="CAST", relation="cast_member")
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "P161" in result["sparql"]

    def test_boolean_query(self):
        frame = self._make_frame(question_type="AWARD", intent="BOOLEAN", relation="award_received")
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "ASK" in result["sparql"]
        assert result["query_type"] == "ASK"

    def test_release_year_query(self):
        frame = self._make_frame(question_type="RELEASE_YEAR", relation="publication_date")
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "P577" in result["sparql"]

    def test_genre_query(self):
        frame = self._make_frame(question_type="GENRE", relation="genre")
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "P136" in result["sparql"]

    def test_query_has_prefix(self):
        frame = self._make_frame()
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "PREFIX wd:" in result["sparql"]
        assert "PREFIX wdt:" in result["sparql"]

    def test_query_has_where_clause(self):
        frame = self._make_frame()
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "WHERE" in result["sparql"]
        assert "}" in result["sparql"]

    def test_query_has_label_service(self):
        frame = self._make_frame()
        entity_qids = {"primary": {"qid": "Q25188", "label": "Inception"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "wikibase:label" in result["sparql"]

    def test_filter_query(self):
        frame = self._make_frame(
            question_type="MULTI_HOP", intent="FILTER",
            primary_entity="Christopher Nolan", primary_entity_type="PERSON",
            is_multi_hop=True,
        )
        entity_qids = {"primary": {"qid": "Q25191", "label": "Christopher Nolan"}, "secondary": None}
        result = build_query(frame, entity_qids)
        assert "Q25191" in result["sparql"]
        assert "Q11424" in result["sparql"]  # Film class


class TestSelectTemplate:
    """Test template selection logic."""

    def _make_frame(self, **kwargs):
        defaults = {
            "question_type": "DIRECTOR",
            "intent": "LOOKUP",
            "primary_entity": "Inception",
            "primary_entity_type": "MOVIE",
            "relation": "director",
        }
        defaults.update(kwargs)
        return SemanticFrame(**defaults)

    def test_director_lookup(self):
        frame = self._make_frame()
        assert select_template(frame) == "SINGLE_HOP_LOOKUP"

    def test_award_boolean(self):
        frame = self._make_frame(question_type="AWARD", intent="BOOLEAN")
        assert select_template(frame) == "BOOLEAN"

    def test_release_year(self):
        frame = self._make_frame(question_type="RELEASE_YEAR")
        assert select_template(frame) == "RELEASE_YEAR"

    def test_genre(self):
        frame = self._make_frame(question_type="GENRE")
        assert select_template(frame) == "GENRE"


class TestPropertyMap:
    """Test that property map has all required properties."""

    def test_director_property(self):
        assert PROPERTY_MAP["director"] == "P57"

    def test_cast_member_property(self):
        assert PROPERTY_MAP["cast_member"] == "P161"

    def test_genre_property(self):
        assert PROPERTY_MAP["genre"] == "P136"

    def test_publication_date_property(self):
        assert PROPERTY_MAP["publication_date"] == "P577"

    def test_award_received_property(self):
        assert PROPERTY_MAP["award_received"] == "P166"
