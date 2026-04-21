"""
Tests for Module 1 — Preprocessor
Tests tokenization, question word extraction, NER, and noun chunks.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from pipeline.preprocessor import preprocess, get_question_word, get_root_verb


class TestPreprocess:
    """Test the preprocess function on sample questions."""

    def test_basic_question(self):
        result = preprocess("Who directed Inception?")
        assert result["original"] == "Who directed Inception?"
        assert result["normalized"] == "who directed inception?"
        assert len(result["tokens"]) > 0

    def test_question_word_who(self):
        result = preprocess("Who directed Inception?")
        assert result["question_word"] == "who"

    def test_question_word_what(self):
        result = preprocess("What genre is Parasite?")
        assert result["question_word"] == "what"

    def test_question_word_when(self):
        result = preprocess("When was Inception released?")
        assert result["question_word"] == "when"

    def test_question_word_how(self):
        result = preprocess("How much did Inception earn?")
        assert result["question_word"] == "how"

    def test_tokens_have_pos(self):
        result = preprocess("Who directed Inception?")
        for token in result["tokens"]:
            assert "pos" in token
            assert "dep" in token
            assert "lemma" in token

    def test_noun_chunks_extracted(self):
        result = preprocess("What genre is The Dark Knight?")
        assert isinstance(result["noun_chunks"], list)

    def test_root_verb_extracted(self):
        result = preprocess("Who directed Inception?")
        assert result["root_verb"] != ""

    def test_empty_input_no_crash(self):
        result = preprocess("")
        assert result["original"] == ""
        assert result["tokens"] == []
        assert result["question_word"] == ""

    def test_malformed_input_no_crash(self):
        result = preprocess("???!!!")
        assert isinstance(result, dict)
        assert "tokens" in result

    def test_entities_list(self):
        result = preprocess("Who directed Inception?")
        assert isinstance(result["entities"], list)


class TestGetQuestionWord:
    """Test question word extraction."""

    def test_who(self):
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("Who directed Inception?")
        assert get_question_word(doc) == "who"

    def test_what(self):
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("What genre is Parasite?")
        assert get_question_word(doc) == "what"

    def test_when(self):
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("When was Inception released?")
        assert get_question_word(doc) == "when"

    def test_where(self):
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("Where was The Godfather filmed?")
        assert get_question_word(doc) == "where"
