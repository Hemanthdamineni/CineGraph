"""
Persistent Knowledge Graph Store
Stores nodes and edges in data/graph_store.json.
Seeds from eval_dataset.json on first load, grows with every /ask query.
"""

import json
import os
import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GRAPH_FILE = os.path.join(DATA_DIR, "graph_store.json")
EVAL_FILE = os.path.join(DATA_DIR, "eval_dataset.json")


class KnowledgeGraphStore:
    """Thread-safe persistent knowledge graph."""

    def __init__(self):
        self._lock = threading.Lock()
        self.nodes: dict[str, dict] = {}   # id -> {id, label, type, qid}
        self.edges: list[dict] = []         # [{source, target, relation}]
        self._edge_set: set[str] = set()    # for dedup
        self.last_traversal: list[str] = [] # node ids touched by last query
        self._load_or_seed()

    # ── Persistence ──────────────────────────────────────────────

    def _load_or_seed(self):
        """Load from disk or seed from eval_dataset."""
        if os.path.exists(GRAPH_FILE):
            try:
                with open(GRAPH_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for n in data.get("nodes", []):
                    self.nodes[n["id"]] = n
                for e in data.get("edges", []):
                    key = f"{e['source']}|{e['target']}|{e['relation']}"
                    if key not in self._edge_set:
                        self.edges.append(e)
                        self._edge_set.add(key)
                logger.info(f"KG loaded: {len(self.nodes)} nodes, {len(self.edges)} edges")
                return
            except Exception as e:
                logger.warning(f"Failed to load graph_store.json: {e}")

        # Seed from eval_dataset
        self._seed_from_eval()
        self._save()

    def _save(self):
        """Persist graph to disk."""
        try:
            data = {
                "nodes": list(self.nodes.values()),
                "edges": self.edges,
            }
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(GRAPH_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save graph: {e}")

    # ── Seeding ──────────────────────────────────────────────────

    def _seed_from_eval(self):
        """Build initial graph from eval_dataset.json ground truth."""
        try:
            with open(EVAL_FILE, "r", encoding="utf-8") as f:
                evals = json.load(f)
        except Exception as e:
            logger.error(f"Cannot seed graph: {e}")
            return

        for item in evals:
            qt = item.get("question_type", "")
            question = item.get("question", "")
            answer = item.get("expected_answer", "")

            # Extract movie name from question
            movie_name = self._extract_movie_from_question(question)
            if not movie_name:
                continue

            movie_id = self._node_id("movie", movie_name)
            self._add_node(movie_id, movie_name, "movie")

            if qt == "DIRECTOR" and isinstance(answer, str):
                person_id = self._node_id("director", answer)
                self._add_node(person_id, answer, "director")
                self._add_edge(movie_id, person_id, "directed_by")

            elif qt == "CAST" and isinstance(answer, list):
                for actor in answer[:4]:
                    actor_id = self._node_id("actor", actor)
                    self._add_node(actor_id, actor, "actor")
                    self._add_edge(movie_id, actor_id, "cast_member")

            elif qt == "GENRE" and isinstance(answer, list):
                for genre in answer[:3]:
                    genre_id = self._node_id("genre", genre)
                    self._add_node(genre_id, genre, "genre")
                    self._add_edge(movie_id, genre_id, "genre")

        logger.info(f"KG seeded: {len(self.nodes)} nodes, {len(self.edges)} edges")

    def _extract_movie_from_question(self, question: str) -> Optional[str]:
        """Extract movie title from eval question using known titles."""
        known_movies = [
            "Inception", "The Dark Knight", "Interstellar", "The Godfather",
            "Forrest Gump", "Schindler's List", "Titanic", "Parasite",
            "The Matrix", "Oppenheimer", "La La Land", "Pulp Fiction",
            "Shutter Island", "Saving Private Ryan", "Cast Away",
            "The Green Mile", "Dunkirk", "Tenet", "Memento",
        ]
        q_lower = question.lower()
        for movie in known_movies:
            if movie.lower() in q_lower:
                return movie
        return None

    # ── Graph Mutation ───────────────────────────────────────────

    def add_from_result(self, result: dict):
        """Add nodes/edges from a pipeline result. Called after every /ask."""
        with self._lock:
            try:
                pe = result.get("primary_entity", {}) or {}
                qt = result.get("question_type", "")
                raw = result.get("raw_results", [])
                entity_text = pe.get("text", "")
                entity_qid = pe.get("qid")

                if not entity_text:
                    return

                traversal = []

                # Add primary entity node
                primary_id = self._node_id("movie", entity_text)
                self._add_node(primary_id, entity_text, "movie", qid=entity_qid)
                traversal.append(primary_id)

                # Map question_type to relation and answer node type
                type_map = {
                    "DIRECTOR": ("directed_by", "director"),
                    "CAST": ("cast_member", "actor"),
                    "GENRE": ("genre", "genre"),
                    "RELEASE_YEAR": ("released", "year"),
                    "PLOT": ("about", "topic"),
                    "AWARD": ("won_award", "award"),
                    "BOX_OFFICE": ("box_office", "amount"),
                }

                relation, node_type = type_map.get(qt, ("related_to", "entity"))

                for val in raw[:6]:
                    val_str = str(val)
                    answer_id = self._node_id(node_type, val_str)
                    self._add_node(answer_id, val_str, node_type)
                    self._add_edge(primary_id, answer_id, relation)
                    traversal.append(answer_id)

                self.last_traversal = traversal
                self._save()

            except Exception as e:
                logger.error(f"Error adding to KG: {e}")

    def _add_node(self, node_id: str, label: str, node_type: str, qid: str = None):
        """Add a node if not already present."""
        if node_id not in self.nodes:
            self.nodes[node_id] = {
                "id": node_id,
                "label": label,
                "type": node_type,
                "qid": qid,
            }
        elif qid and not self.nodes[node_id].get("qid"):
            self.nodes[node_id]["qid"] = qid

    def _add_edge(self, source: str, target: str, relation: str):
        """Add an edge if not duplicate."""
        key = f"{source}|{target}|{relation}"
        if key not in self._edge_set:
            self.edges.append({
                "source": source,
                "target": target,
                "relation": relation,
            })
            self._edge_set.add(key)

    @staticmethod
    def _node_id(node_type: str, label: str) -> str:
        """Generate a deterministic node ID."""
        clean = label.lower().strip().replace(" ", "_").replace("'", "")
        return f"{node_type}_{clean}"

    # ── Query ────────────────────────────────────────────────────

    def get_full_graph(self) -> dict:
        """Return the full graph for the frontend."""
        with self._lock:
            return {
                "nodes": list(self.nodes.values()),
                "edges": self.edges,
                "last_traversal": self.last_traversal,
                "stats": {
                    "total_nodes": len(self.nodes),
                    "total_edges": len(self.edges),
                },
            }
