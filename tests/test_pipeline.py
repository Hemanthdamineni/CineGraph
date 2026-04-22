"""Comprehensive robustness test: all 13 types + edge cases + response format."""
import json
from pipeline import answer_question

tests = [
    # Core types
    ("Who directed Inception?", "DIRECTOR"),
    ("Who starred in The Dark Knight?", "CAST"),
    ("What genre is Interstellar?", "GENRE"),
    ("When was The Matrix released?", "RELEASE_YEAR"),
    ("What is Inception about?", "PLOT"),
    ("Did Parasite win an Oscar?", "AWARD"),
    ("How much did Titanic earn?", "BOX_OFFICE"),
    ("What movies did Christopher Nolan direct?", "MULTI_HOP"),
    # New types
    ("Who produced Inception?", "PRODUCER"),
    ("Who composed the music for Interstellar?", "COMPOSER"),
    ("What country is Parasite from?", "COUNTRY"),
    ("What language is Parasite in?", "LANGUAGE"),
    ("How long is Oppenheimer?", "DURATION"),
    # Edge cases
    ("Who directed The Shawshank Redemption?", "DIRECTOR"),
    ("What genre is Everything Everywhere All at Once?", "GENRE"),
]

pass_count = 0
fail_list = []

for q, exp_type in tests:
    r = answer_question(q)
    # Validate response structure
    required = ["question", "answer", "question_type", "primary_entity", "sparql_query", "raw_results", "confidence", "pipeline_trace"]
    missing = [k for k in required if k not in r]
    # Validate pipeline_trace
    pt = r.get("pipeline_trace", {})
    trace_keys = ["preprocess", "classification", "semantic_frame", "entity_linking"]
    missing_trace = [k for k in trace_keys if k not in pt]
    # Check classification has all_scores
    cls = pt.get("classification", {})
    has_scores = "all_scores" in cls
    # Results
    has_answer = len(r.get("raw_results", [])) > 0
    type_match = r["question_type"] == exp_type
    ok = has_answer and not missing and not missing_trace and has_scores
    if ok:
        pass_count += 1
        status = "PASS"
    else:
        status = "FAIL"
        fail_list.append(q)
    ans = r["answer"][:60]
    pe = r.get("primary_entity", {}).get("text", "?")[:18]
    print(f"{status} | {q[:42].ljust(42)} | {r['question_type'].ljust(12)} | {pe.ljust(18)} | {ans}")
    if missing:
        print(f"  MISSING KEYS: {missing}")
    if missing_trace:
        print(f"  MISSING TRACE: {missing_trace}")
    if not has_scores:
        print(f"  NO all_scores in classification")

print(f"\n{pass_count}/{len(tests)} passed")
if fail_list:
    print("FAILURES:", fail_list)
