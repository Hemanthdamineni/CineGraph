"""
Pipeline Orchestrator
Wires all 8 modules together into the answer_question() function.
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from pipeline.preprocessor import preprocess
from pipeline.classifier import classify_question
from pipeline.semantic_parser import parse
from pipeline.entity_linker import link_entity
from pipeline.query_builder import build_query
from pipeline.graph_executor import execute_query
from pipeline.nlg import generate_answer
from pipeline.llm_fallback import llm_classify, llm_extract_frame

logger = logging.getLogger(__name__)

# Threshold below which we consult Gemini for a second opinion
LLM_FALLBACK_THRESHOLD = 0.6


def answer_question(question: str) -> dict:
    """
    Full pipeline with tiered classification:
    1. N-gram classifier (fast, local)
    2. If confidence < 0.6 → Gemini LLM fallback (accurate, remote)
    """
    try:
        # Step 1: Preprocess
        preprocess_result = preprocess(question)

        # Step 2: Classify — N-gram first, Gemini fallback
        classification = classify_question(
            preprocess_result["normalized"],
            preprocess_result.get("question_word", "")
        )

        llm_used = False
        if classification.get("confidence", 0) < LLM_FALLBACK_THRESHOLD:
            logger.info(f"N-gram confidence {classification['confidence']:.2f} < {LLM_FALLBACK_THRESHOLD}, trying Gemini...")
            llm_cls = llm_classify(question)
            if llm_cls:
                classification["type"] = llm_cls["type"]
                classification["label"] = llm_cls["type"]
                classification["confidence"] = llm_cls["confidence"]
                classification["llm_fallback"] = True
                llm_used = True
                logger.info(f"Gemini classified as: {llm_cls['type']} ({llm_cls['confidence']:.2f})")

        # Step 3: Semantic parsing
        frame = parse(preprocess_result, classification)

        # Step 3b: If entity is empty, try Gemini extraction
        if not frame.primary_entity and not llm_used:
            llm_frame = llm_extract_frame(question)
            if llm_frame and llm_frame.get("primary_entity"):
                frame.primary_entity = llm_frame["primary_entity"]
                frame.primary_entity_type = llm_frame.get("primary_entity_type", "MOVIE")
                if llm_frame.get("relation"):
                    frame.relation = llm_frame["relation"]
                logger.info(f"Gemini extracted entity: {frame.primary_entity}")

        # Step 4: Entity linking
        primary_linked = link_entity(
            frame.primary_entity,
            frame.primary_entity_type,
            frame.temporal_constraint or ""
        )

        secondary_linked = None
        if frame.secondary_entity:
            secondary_linked = link_entity(
                frame.secondary_entity,
                frame.secondary_entity_type or "",
                frame.temporal_constraint or ""
            )

        entity_qids = {
            "primary": primary_linked,
            "secondary": secondary_linked,
        }

        # Handle entity not found
        if not primary_linked.get("found", False):
            return {
                "question": question,
                "answer": f"I couldn't find '{frame.primary_entity}' in the knowledge graph.",
                "question_type": frame.question_type,
                "primary_entity": {"text": frame.primary_entity, "qid": None},
                "sparql_query": None,
                "raw_results": [],
                "confidence": classification.get("confidence", 0.0),
                "pipeline_trace": {
                    "preprocess": preprocess_result,
                    "classification": classification,
                    "semantic_frame": _frame_to_dict(frame),
                    "entity_linking": entity_qids,
                    "query": None,
                    "execution": None,
                },
            }

        # Step 5: Build SPARQL query
        query_dict = build_query(frame, entity_qids)

        # Step 6: Execute query
        execution_result = execute_query(query_dict)

        # Step 7: Generate answer
        entity_labels = {
            "primary": primary_linked.get("label", frame.primary_entity),
            "secondary": (
                secondary_linked.get("label", frame.secondary_entity)
                if secondary_linked else None
            ),
        }
        answer_dict = generate_answer(frame, execution_result, entity_labels)

        return {
            "question": question,
            "answer": answer_dict["answer"],
            "question_type": frame.question_type,
            "primary_entity": {
                "text": frame.primary_entity,
                "qid": primary_linked.get("qid"),
            },
            "sparql_query": query_dict.get("sparql"),
            "raw_results": execution_result.get("results", []),
            "confidence": classification.get("confidence", 0.0),
            "pipeline_trace": {
                "preprocess": preprocess_result,
                "classification": classification,
                "semantic_frame": _frame_to_dict(frame),
                "entity_linking": entity_qids,
                "query": query_dict,
                "execution": execution_result,
            },
        }

    except Exception as e:
        logger.error(f"Pipeline error for '{question}': {e}")
        return {
            "question": question,
            "answer": "An error occurred while processing your question. Please try again.",
            "question_type": "UNKNOWN",
            "primary_entity": {"text": "", "qid": None},
            "sparql_query": None,
            "raw_results": [],
            "confidence": 0.0,
            "pipeline_trace": {"error": str(e)},
        }


def _frame_to_dict(frame) -> dict:
    """Convert SemanticFrame to dict safely."""
    try:
        return vars(frame)
    except Exception:
        return {"error": "Could not serialize frame"}
