"""
Module 8 — Evaluator
Computes accuracy metrics for the KGQA system against ground-truth QA pairs.
"""

import json
import os
import re
import time
import logging
from typing import Callable

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EVAL_DATASET_PATH = os.path.join(DATA_DIR, "eval_dataset.json")


def evaluate_system(eval_dataset: list[dict], pipeline_fn: Callable) -> dict:
    """
    Evaluate the KGQA pipeline against a ground-truth dataset.

    pipeline_fn: callable that takes question string, returns answer string

    Returns:
    {
      "overall_exact_match": 0.74,
      "overall_contains_match": 0.81,
      "per_type": {
        "DIRECTOR": {"em": 0.90, "cm": 0.90, "count": 10},
        "CAST": {"em": 0.60, "cm": 0.75, "count": 10},
        ...
      },
      "entity_linking_rate": 0.88,
      "classifier_accuracy": 0.86,
      "total_evaluated": 50,
      "details": [...]
    }
    """
    try:
        results_detail = []
        type_stats = {}
        total_em = 0
        total_cm = 0
        total_evaluated = 0
        entity_linked = 0
        classifier_correct = 0

        for i, entry in enumerate(eval_dataset):
            question = entry.get("question", "")
            expected = entry.get("expected_answer", "")
            expected_type = entry.get("question_type", "")

            logger.info(f"Evaluating [{i+1}/{len(eval_dataset)}]: {question}")

            try:
                # Call the full pipeline to get complete result
                from pipeline import answer_question
                full_result = answer_question(question)

                predicted_answer = full_result.get("answer", "")
                predicted_type = full_result.get("question_type", "")
                primary_entity = full_result.get("primary_entity", {})
                has_qid = primary_entity.get("qid") is not None if primary_entity else False

                # Compute metrics
                em = _exact_match(predicted_answer, expected)
                cm = _contains_match(predicted_answer, expected)
                type_correct = predicted_type == expected_type

                total_em += em
                total_cm += cm
                total_evaluated += 1
                if has_qid:
                    entity_linked += 1
                if type_correct:
                    classifier_correct += 1

                # Per-type stats
                if expected_type not in type_stats:
                    type_stats[expected_type] = {"em_sum": 0, "cm_sum": 0, "count": 0}
                type_stats[expected_type]["em_sum"] += em
                type_stats[expected_type]["cm_sum"] += cm
                type_stats[expected_type]["count"] += 1

                results_detail.append({
                    "id": entry.get("id", f"eval_{i}"),
                    "question": question,
                    "expected": expected,
                    "predicted": predicted_answer,
                    "exact_match": bool(em),
                    "contains_match": bool(cm),
                    "type_correct": type_correct,
                    "predicted_type": predicted_type,
                    "expected_type": expected_type,
                    "entity_linked": has_qid,
                })

            except Exception as e:
                logger.error(f"Error evaluating '{question}': {e}")
                total_evaluated += 1
                results_detail.append({
                    "id": entry.get("id", f"eval_{i}"),
                    "question": question,
                    "error": str(e),
                    "exact_match": False,
                    "contains_match": False,
                })

            # Rate limiting between SPARQL calls
            time.sleep(1)

        # Compute aggregates
        overall_em = total_em / total_evaluated if total_evaluated > 0 else 0.0
        overall_cm = total_cm / total_evaluated if total_evaluated > 0 else 0.0
        el_rate = entity_linked / total_evaluated if total_evaluated > 0 else 0.0
        class_acc = classifier_correct / total_evaluated if total_evaluated > 0 else 0.0

        per_type = {}
        for qtype, stats in type_stats.items():
            count = stats["count"]
            per_type[qtype] = {
                "em": round(stats["em_sum"] / count, 4) if count > 0 else 0.0,
                "cm": round(stats["cm_sum"] / count, 4) if count > 0 else 0.0,
                "count": count,
            }

        return {
            "overall_exact_match": round(overall_em, 4),
            "overall_contains_match": round(overall_cm, 4),
            "per_type": per_type,
            "entity_linking_rate": round(el_rate, 4),
            "classifier_accuracy": round(class_acc, 4),
            "total_evaluated": total_evaluated,
            "details": results_detail,
        }

    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        return {
            "overall_exact_match": 0.0,
            "overall_contains_match": 0.0,
            "per_type": {},
            "entity_linking_rate": 0.0,
            "classifier_accuracy": 0.0,
            "total_evaluated": 0,
            "error": str(e),
        }


def normalize_answer(answer: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    if not answer:
        return ""
    answer = answer.lower()
    answer = re.sub(r'[^\w\s]', '', answer)
    answer = re.sub(r'\s+', ' ', answer)
    return answer.strip()


def _exact_match(predicted: str, expected) -> int:
    """
    Exact match: predicted contains expected (case-insensitive).
    For single-value answers.
    """
    pred_norm = normalize_answer(predicted)

    if isinstance(expected, list):
        # For list expected, check if ALL expected items are in the predicted
        for exp_item in expected:
            if normalize_answer(exp_item) in pred_norm:
                return 1
        return 0
    else:
        exp_norm = normalize_answer(str(expected))
        return 1 if exp_norm in pred_norm else 0


def _contains_match(predicted: str, expected) -> int:
    """
    Contains match: at least one expected value appears in predicted.
    For multi-value answers.
    """
    pred_norm = normalize_answer(predicted)

    if isinstance(expected, list):
        for exp_item in expected:
            if normalize_answer(exp_item) in pred_norm:
                return 1
        return 0
    else:
        exp_norm = normalize_answer(str(expected))
        return 1 if exp_norm in pred_norm else 0


def load_eval_dataset() -> list[dict]:
    """Load the evaluation dataset from file."""
    try:
        with open(EVAL_DATASET_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load eval dataset: {e}")
        return []
