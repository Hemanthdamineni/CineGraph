"""
Tests for Module 2 — Question Classifier
Tests training, prediction, and model save/load.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pytest
import tempfile
from pipeline.classifier import NGramClassifier, classify_question, train_and_save


class TestNGramClassifier:
    """Test the NGramClassifier class."""

    @pytest.fixture
    def sample_data(self):
        return {
            "DIRECTOR": [
                "who directed inception",
                "who was the director of the dark knight",
                "who made interstellar",
                "who directed the movie",
                "director of the film",
            ],
            "CAST": [
                "who starred in inception",
                "who acted in the dark knight",
                "who are the actors in interstellar",
                "cast of the movie",
                "who appeared in the film",
            ],
            "GENRE": [
                "what genre is inception",
                "what type of movie is the dark knight",
                "what kind of film is interstellar",
                "genre of the movie",
                "what category is the film",
            ],
            "RELEASE_YEAR": [
                "when was inception released",
                "when did the dark knight come out",
                "what year was interstellar released",
                "release date of the movie",
                "when did the film come out",
            ],
        }

    @pytest.fixture
    def trained_classifier(self, sample_data):
        clf = NGramClassifier(n=3)
        clf.train(sample_data)
        return clf

    def test_train_creates_models(self, trained_classifier):
        assert len(trained_classifier.models) == 4
        assert "DIRECTOR" in trained_classifier.models
        assert "CAST" in trained_classifier.models

    def test_predict_director(self, trained_classifier):
        predicted, scores = trained_classifier.predict("who directed inception")
        assert predicted == "DIRECTOR"

    def test_predict_cast(self, trained_classifier):
        predicted, scores = trained_classifier.predict("who starred in inception")
        assert predicted == "CAST"

    def test_predict_genre(self, trained_classifier):
        predicted, scores = trained_classifier.predict("what genre is inception")
        assert predicted == "GENRE"

    def test_predict_release_year(self, trained_classifier):
        predicted, scores = trained_classifier.predict("when was inception released")
        assert predicted == "RELEASE_YEAR"

    def test_predict_returns_all_scores(self, trained_classifier):
        predicted, scores = trained_classifier.predict("who directed inception")
        assert len(scores) == 4
        assert all(isinstance(v, float) for v in scores.values())

    def test_save_and_load(self, trained_classifier):
        with tempfile.TemporaryDirectory() as tmpdir:
            trained_classifier.save(tmpdir)
            loaded = NGramClassifier.load(tmpdir)
            predicted, _ = loaded.predict("who directed inception")
            assert predicted == "DIRECTOR"


class TestClassifyQuestion:
    """Test the public classify_question API."""

    def test_classify_returns_dict(self):
        result = classify_question("who directed inception")
        assert isinstance(result, dict)
        assert "type" in result
        assert "confidence" in result
        assert "all_scores" in result

    def test_classify_director(self):
        result = classify_question("who directed inception")
        assert result["type"] == "DIRECTOR"

    def test_classify_has_confidence(self):
        result = classify_question("who directed inception")
        assert 0 <= result["confidence"] <= 1.0

    def test_classify_release_year(self):
        result = classify_question("when was inception released", question_word="when")
        assert result["type"] == "RELEASE_YEAR"

    def test_classify_genre(self):
        result = classify_question("what genre is inception", question_word="what")
        assert result["type"] in ("GENRE", "PLOT")  # These can overlap
