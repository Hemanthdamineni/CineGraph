"""
Module 2 — Question Classifier
N-gram language model with Laplace smoothing for question type classification.
Supports trigram with bigram/unigram backoff.
"""

import json
import math
import os
import pickle
import logging
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

# Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODEL_DIR = os.path.join(DATA_DIR, "ngram_model")
TRAINING_DATA_PATH = os.path.join(DATA_DIR, "question_types.json")

# Question types
QUESTION_TYPES = [
    "DIRECTOR", "CAST", "GENRE", "RELEASE_YEAR",
    "PLOT", "AWARD", "BOX_OFFICE", "MULTI_HOP",
    "PRODUCER", "COMPOSER", "COUNTRY", "LANGUAGE", "DURATION"
]

# Question word priors for boosting
QUESTION_WORD_PRIORS = {
    "who": {"DIRECTOR": 1.5, "CAST": 1.5, "PRODUCER": 1.5, "COMPOSER": 1.5, "MULTI_HOP": 0.5},
    "what": {"GENRE": 1.0, "PLOT": 1.0, "BOX_OFFICE": 0.5, "LANGUAGE": 1.0, "COUNTRY": 1.0, "MULTI_HOP": 0.5},
    "when": {"RELEASE_YEAR": 2.0},
    "how": {"BOX_OFFICE": 1.5, "DURATION": 1.5},
    "did": {"AWARD": 1.5},
    "has": {"AWARD": 1.0},
    "which": {"MULTI_HOP": 1.0},
    "where": {"COUNTRY": 1.5},
}


class NGramClassifier:
    def __init__(self, n: int = 3):
        self.n = n
        self.models = {}       # {class_label: {n: {ngram_tuple: count}}}
        self.class_priors = {}  # {class_label: prior_probability}
        self.vocab = set()
        self.class_totals = {}  # {class_label: {n: total_count}}

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenization with START/END markers."""
        tokens = text.lower().strip().split()
        return ["<START>", "<START>"] + tokens + ["<END>"]

    def _get_ngrams(self, tokens: list[str], n: int) -> list[tuple]:
        """Extract n-grams from token list."""
        return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]

    def train(self, data: dict[str, list[str]]) -> None:
        """
        Train the n-gram model.
        data = {class_label: [question_strings]}
        """
        total_samples = sum(len(v) for v in data.values())

        for label, questions in data.items():
            self.class_priors[label] = len(questions) / total_samples
            self.models[label] = {}
            self.class_totals[label] = {}

            for n in range(1, self.n + 1):
                self.models[label][n] = defaultdict(int)
                total = 0
                for question in questions:
                    tokens = self._tokenize(question)
                    for token in tokens:
                        self.vocab.add(token)
                    ngrams = self._get_ngrams(tokens, n)
                    for ngram in ngrams:
                        self.models[label][n][ngram] += 1
                        total += 1
                self.class_totals[label][n] = total

        logger.info(f"Trained NGramClassifier: {len(data)} classes, vocab size={len(self.vocab)}")

    def _log_prob(self, ngram: tuple, label: str, n: int) -> float:
        """Compute log probability with Laplace smoothing."""
        V = len(self.vocab)
        count = self.models[label][n].get(ngram, 0)
        total = self.class_totals[label][n]
        return math.log((count + 1) / (total + V))

    def predict(self, question: str, question_word: str = "") -> tuple[str, dict[str, float]]:
        """
        Returns (predicted_class, {class: log_prob}).
        Uses trigram with bigram/unigram backoff.
        """
        tokens = self._tokenize(question)
        scores = {}

        for label in self.models:
            log_p = math.log(self.class_priors.get(label, 1e-10))

            # Compute score using trigrams with backoff
            trigrams = self._get_ngrams(tokens, 3)
            bigrams = self._get_ngrams(tokens, 2)
            unigrams = self._get_ngrams(tokens, 1)

            for trigram in trigrams:
                if self.models[label][3].get(trigram, 0) > 0:
                    log_p += self._log_prob(trigram, label, 3)
                else:
                    # Backoff to bigram
                    bigram = trigram[1:]
                    if self.models[label][2].get(bigram, 0) > 0:
                        log_p += self._log_prob(bigram, label, 2)
                    else:
                        # Backoff to unigram
                        unigram = (trigram[2],)
                        log_p += self._log_prob(unigram, label, 1)

            # Apply question word prior boost
            if question_word and question_word in QUESTION_WORD_PRIORS:
                boost = QUESTION_WORD_PRIORS[question_word].get(label, 0.0)
                log_p += boost

            scores[label] = log_p

        # Find best class
        best_label = max(scores, key=scores.get)
        return best_label, scores

    def save(self, path: str) -> None:
        """Save model to path directory."""
        os.makedirs(path, exist_ok=True)

        # Convert defaultdicts to regular dicts for pickling; convert tuple keys to strings
        model_data = {
            "models": {},
            "class_priors": self.class_priors,
            "vocab": list(self.vocab),
            "class_totals": dict(self.class_totals),
            "n": self.n,
        }

        for label in self.models:
            model_data["models"][label] = {}
            for n in self.models[label]:
                # Convert tuple keys for JSON-safe pickling
                model_data["models"][label][n] = dict(self.models[label][n])

        with open(os.path.join(path, "ngram_model.pkl"), "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "NGramClassifier":
        """Load from pickle."""
        model_path = os.path.join(path, "ngram_model.pkl")
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        classifier = cls(n=model_data["n"])
        classifier.class_priors = model_data["class_priors"]
        classifier.vocab = set(model_data["vocab"])
        classifier.class_totals = model_data["class_totals"]

        classifier.models = {}
        for label in model_data["models"]:
            classifier.models[label] = {}
            for n_str, ngram_counts in model_data["models"][label].items():
                n = int(n_str) if isinstance(n_str, str) else n_str
                classifier.models[label][n] = defaultdict(int, ngram_counts)

        return classifier


def _ensure_model_trained() -> NGramClassifier:
    """Ensure the model is trained and saved, then load it."""
    model_path = os.path.join(MODEL_DIR, "ngram_model.pkl")

    if os.path.exists(model_path):
        return NGramClassifier.load(MODEL_DIR)

    # Train from scratch
    logger.info("No saved model found. Training from question_types.json...")
    if not os.path.exists(TRAINING_DATA_PATH):
        raise FileNotFoundError(f"Training data not found at {TRAINING_DATA_PATH}")

    with open(TRAINING_DATA_PATH, "r") as f:
        training_data = json.load(f)

    classifier = NGramClassifier(n=3)
    classifier.train(training_data)
    classifier.save(MODEL_DIR)
    return classifier


# Module-level cached classifier
_classifier: Optional[NGramClassifier] = None


def classify_question(normalized_question: str, question_word: str = "") -> dict:
    """
    Public API. Loads model from data/ngram_model/, returns:
    {"type": "DIRECTOR", "confidence": 0.87, "all_scores": {...}}
    """
    global _classifier

    try:
        if _classifier is None:
            _classifier = _ensure_model_trained()

        predicted_class, all_scores = _classifier.predict(normalized_question, question_word)

        # Compute confidence via softmax-like normalization of log probs
        max_score = max(all_scores.values())
        exp_scores = {k: math.exp(v - max_score) for k, v in all_scores.items()}
        total_exp = sum(exp_scores.values())
        confidence = exp_scores[predicted_class] / total_exp if total_exp > 0 else 0.0

        # Normalize scores to 0-1 probabilities via softmax
        normalized_scores = {k: round(v / total_exp, 4) if total_exp > 0 else 0.0
                             for k, v in exp_scores.items()}

        return {
            "type": predicted_class,
            "label": predicted_class,
            "confidence": round(confidence, 4),
            "all_scores": normalized_scores,
        }

    except Exception as e:
        logger.error(f"Classification error: {e}")
        return {
            "type": "DIRECTOR",
            "confidence": 0.0,
            "all_scores": {},
        }


def train_and_save():
    """Force retrain and save the model."""
    global _classifier
    with open(TRAINING_DATA_PATH, "r") as f:
        training_data = json.load(f)

    classifier = NGramClassifier(n=3)
    classifier.train(training_data)
    classifier.save(MODEL_DIR)
    _classifier = classifier
    return classifier
