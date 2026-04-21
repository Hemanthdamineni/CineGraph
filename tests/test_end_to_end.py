"""
Tests for End-to-End Pipeline
10 golden questions with expected answers. Must pass at least 7/10.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


# Skip all tests in this module if network is unavailable
pytestmark = pytest.mark.skipif(
    os.getenv("SKIP_NETWORK_TESTS", "false").lower() == "true",
    reason="Skipping network-dependent end-to-end tests",
)


class TestEndToEnd:
    """End-to-end pipeline tests with golden questions."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Import pipeline once."""
        from pipeline import answer_question
        self.answer_question = answer_question

    def _assert_answer_contains(self, question: str, expected_substring: str):
        """Helper: assert the answer contains the expected substring (case-insensitive)."""
        result = self.answer_question(question)
        assert result is not None, f"Pipeline returned None for: {question}"
        assert "answer" in result, f"No 'answer' key in result for: {question}"
        answer_lower = result["answer"].lower()
        assert expected_substring.lower() in answer_lower, (
            f"Expected '{expected_substring}' in answer for '{question}', "
            f"got: '{result['answer']}'"
        )

    def _assert_has_results(self, question: str):
        """Helper: assert the pipeline returns non-empty results."""
        result = self.answer_question(question)
        assert result is not None
        assert "answer" in result
        assert result["answer"] != ""
        # Should not be an error message
        assert "error occurred" not in result["answer"].lower()

    def test_who_directed_inception(self):
        """Golden test 1: Who directed Inception? → Christopher Nolan"""
        self._assert_answer_contains("Who directed Inception?", "Christopher Nolan")

    def test_who_directed_the_godfather(self):
        """Golden test 2: Who directed The Godfather? → Francis Ford Coppola"""
        self._assert_answer_contains("Who directed The Godfather?", "Coppola")

    def test_genre_inception(self):
        """Golden test 3: What genre is Inception? → should return genre info"""
        self._assert_has_results("What genre is Inception?")

    def test_when_released_inception(self):
        """Golden test 4: When was Inception released? → 2010"""
        self._assert_answer_contains("When was Inception released?", "2010")

    def test_cast_inception(self):
        """Golden test 5: Who starred in Inception? → should have cast info"""
        self._assert_has_results("Who starred in Inception?")

    def test_award_inception(self):
        """Golden test 6: Did Inception win any awards? → Yes"""
        result = self.answer_question("Did Inception win any awards?")
        assert result is not None
        assert "answer" in result
        # Should have some answer (yes or award list)
        assert len(result["answer"]) > 10

    def test_pipeline_trace(self):
        """Golden test 7: Pipeline trace should be populated."""
        result = self.answer_question("Who directed Inception?")
        assert "pipeline_trace" in result
        trace = result["pipeline_trace"]
        assert "preprocess" in trace
        assert "classification" in trace
        assert "semantic_frame" in trace
        assert "entity_linking" in trace
        assert "query" in trace
        assert "execution" in trace

    def test_question_type_detected(self):
        """Golden test 8: Question type should be correctly detected."""
        result = self.answer_question("Who directed Inception?")
        assert result["question_type"] == "DIRECTOR"

    def test_sparql_query_generated(self):
        """Golden test 9: SPARQL query should be generated."""
        result = self.answer_question("Who directed Inception?")
        assert result["sparql_query"] is not None
        assert "SELECT" in result["sparql_query"] or "ASK" in result["sparql_query"]

    def test_entity_linked(self):
        """Golden test 10: Entity should be linked to QID."""
        result = self.answer_question("Who directed Inception?")
        assert result["primary_entity"]["qid"] is not None
        assert result["primary_entity"]["qid"] == "Q25188"


class TestEdgeCases:
    """Test edge cases and error handling."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from pipeline import answer_question
        self.answer_question = answer_question

    def test_empty_question(self):
        result = self.answer_question("")
        assert result is not None
        assert "answer" in result

    def test_nonsense_question(self):
        result = self.answer_question("asdfghjkl qwerty")
        assert result is not None
        assert "answer" in result

    def test_very_long_question(self):
        result = self.answer_question("Who directed " + "the movie " * 50 + "Inception?")
        assert result is not None
        assert "answer" in result
