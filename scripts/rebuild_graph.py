"""
Rebuild the knowledge graph from scratch.
Deletes the stale graph_store.json so KnowledgeGraphStore re-seeds
from eval_dataset.json on the next load.

Usage:
    pixi run rebuild-graph
    # or directly:
    python scripts/rebuild_graph.py
"""

import os
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

# Ensure project root is on sys.path regardless of cwd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

GRAPH_FILE = os.path.join(ROOT, "data", "graph_store.json")

if os.path.exists(GRAPH_FILE):
    os.remove(GRAPH_FILE)
    print(f"Removed stale graph_store.json")
else:
    print("graph_store.json not found — will seed from scratch.")

from knowledge_graph import KnowledgeGraphStore  # noqa: E402

kg = KnowledgeGraphStore()
print(f"Graph rebuilt: {len(kg.nodes)} nodes, {len(kg.edges)} edges")
