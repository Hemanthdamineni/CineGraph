"""
Module 1 — Preprocessor
Takes raw question string → returns structured NLP analysis dict used by all downstream modules.
Uses spaCy en_core_web_sm for tokenization, POS tagging, dependency parsing, and NER.
"""

import spacy
from typing import TypedDict, List
import logging

logger = logging.getLogger(__name__)

# Load spaCy model once at module level
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")
    nlp = None


class TokenInfo(TypedDict):
    text: str
    lemma: str
    pos: str          # NOUN, VERB, PROPN, etc.
    tag: str          # Fine-grained POS
    dep: str          # nsubj, dobj, prep, etc.
    head: str         # head token text
    is_stop: bool
    ent_type: str     # PERSON, ORG, WORK_OF_ART, DATE, "" if none


class PreprocessResult(TypedDict):
    original: str
    normalized: str
    tokens: List[TokenInfo]
    entities: List[dict]       # [{"text": "Inception", "label": "WORK_OF_ART", "start": 0, "end": 9}]
    noun_chunks: List[str]
    question_word: str         # "who", "what", "when", "where", "which", "how", "is", "did", ""
    root_verb: str             # lemma of root token


# Map spaCy NER labels to simplified labels
NER_LABEL_MAP = {
    "PERSON": "PERSON",
    "WORK_OF_ART": "MOVIE",
    "PRODUCT": "MOVIE",
    "ORG": "ORG",
    "DATE": "DATE",
    "TIME": "DATE",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
}


def preprocess(question: str) -> PreprocessResult:
    """
    Main entry point. Returns full NLP analysis of the question.
    Never raises an exception — always returns a valid dict.
    """
    try:
        if not question or not isinstance(question, str):
            return _empty_result(question or "")

        if nlp is None:
            return _empty_result(question)

        original = question
        normalized = question.strip().lower()

        # Process with spaCy (use original case for better NER)
        doc = nlp(question.strip())

        # Extract tokens
        tokens: List[TokenInfo] = []
        for token in doc:
            ent_type = ""
            for ent in doc.ents:
                if token.idx >= ent.start_char and token.idx < ent.end_char:
                    ent_type = NER_LABEL_MAP.get(ent.label_, ent.label_)
                    break

            tokens.append(TokenInfo(
                text=token.text,
                lemma=token.lemma_.lower(),
                pos=token.pos_,
                tag=token.tag_,
                dep=token.dep_,
                head=token.head.text,
                is_stop=token.is_stop,
                ent_type=ent_type,
            ))

        # Extract entities
        entities = []
        for ent in doc.ents:
            simplified_label = NER_LABEL_MAP.get(ent.label_, ent.label_)
            entities.append({
                "text": ent.text,
                "label": simplified_label,
                "original_label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })

        # Extract noun chunks (filter out pure stop words)
        noun_chunks = []
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.strip()
            # Skip chunks that are pure stop words or question words
            if chunk_text.lower() in ("who", "what", "when", "where", "which", "how", "it", "they"):
                continue
            # Skip chunks that are only stop words
            chunk_doc = nlp(chunk_text)
            if all(t.is_stop for t in chunk_doc):
                continue
            noun_chunks.append(chunk_text)

        # Get question word and root verb
        question_word = get_question_word(doc)
        root_verb = get_root_verb(doc)

        return PreprocessResult(
            original=original,
            normalized=normalized,
            tokens=tokens,
            entities=entities,
            noun_chunks=noun_chunks,
            question_word=question_word,
            root_verb=root_verb,
        )

    except Exception as e:
        logger.error(f"Preprocessor error: {e}")
        return _empty_result(question if isinstance(question, str) else "")


def get_question_word(doc) -> str:
    """
    Returns the WH-word or auxiliary (who/what/when/where/which/how/is/did/does).
    Check first token first, then scan all tokens for WH POS tags.
    """
    try:
        question_words = {"who", "what", "when", "where", "which", "how", "is", "did", "does", "was", "were", "are", "do", "has", "have", "can", "could"}

        # Check first token
        if doc and len(doc) > 0:
            first_token = doc[0].text.lower()
            if first_token in question_words:
                return first_token

        # Scan for WH POS tags
        for token in doc:
            if token.tag_ in ("WP", "WP$", "WRB", "WDT"):
                return token.text.lower()

        # Check for question words anywhere
        for token in doc:
            if token.text.lower() in question_words:
                return token.text.lower()

        return ""
    except Exception:
        return ""


def get_root_verb(doc) -> str:
    """
    Returns lemma of the syntactic root if it is a VERB, else empty string.
    """
    try:
        for token in doc:
            if token.dep_ == "ROOT":
                if token.pos_ in ("VERB", "AUX"):
                    return token.lemma_.lower()
                break
        return ""
    except Exception:
        return ""


def _empty_result(question: str) -> PreprocessResult:
    """Returns a valid but empty PreprocessResult."""
    return PreprocessResult(
        original=question,
        normalized=question.strip().lower() if question else "",
        tokens=[],
        entities=[],
        noun_chunks=[],
        question_word="",
        root_verb="",
    )
