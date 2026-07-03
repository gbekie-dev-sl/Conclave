"""Conclave: memory engine with pure numpy vector indexing."""

import json
import os
import re
import time
import logging
from typing import List, Dict, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from openai import OpenAI
from src.config import data_path, get_dashscope_config, seed_path as resolve_seed_path

logger = logging.getLogger(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDING_BATCH_SIZE = 10
EMBEDDING_MODEL = os.getenv("CONCLAVE_EMBEDDING_MODEL", "text-embedding-v4")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "but", "by", "for",
    "from", "in", "is", "it", "not", "of", "on", "or", "the", "this", "to",
    "when", "with",
}


class MemoryEngine:
    """Zero-external-dependency memory engine using numpy for vector indexing.

    - Retrieval: O(n*d) cosine similarity via vectorized matmul (n=lessons, d=embed_dim).
      At hackathon scale this is effectively instant; production scale would use an ANN index.
    - Forgetting: lessons with confidence < 0.3 or age > 10 sessions are archived.
    - Pre-seeding: bootstraps from seed_memory.json if session_memory.json is absent.
    """

    def __init__(
        self,
        memory_path: str = "session_memory.json",
        index_path: str = "session_memory_index.npy",
        archive_path: str = "session_memory_archive.json",
        seed_path: str = "seed_memory.json",
        enable_api: bool = True,
    ):
        self.memory_path = data_path(memory_path)
        self.index_path = data_path(index_path)
        self.archive_path = data_path(archive_path)
        self.seed_path = resolve_seed_path(seed_path)
        self.enable_api = enable_api

        config = get_dashscope_config()
        for warning in config.warnings:
            logger.warning(warning)
        self.client = (
            OpenAI(api_key=config.api_key, base_url=config.base_url)
            if config.api_key and enable_api
            else None
        )

        self.lessons: List[Dict] = []
        self.index: Optional[np.ndarray] = None
        self._load()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if os.path.exists(self.memory_path):
            with open(self.memory_path, "r", encoding="utf-8") as f:
                self.lessons = json.load(f)
            if os.path.exists(self.index_path):
                try:
                    self.index = np.load(self.index_path)
                except Exception as exc:
                    logger.warning("Failed to load memory index; rebuilding: %s", exc)
                    self.index = None
            else:
                self.index = None

            if self.index is None or self.index.shape[0] != len(self.lessons):
                message = "Memory index mismatch (%s vectors for %d lessons); rebuilding."
                args = (0 if self.index is None else self.index.shape[0], len(self.lessons))
                if self.client:
                    logger.warning(message, *args)
                else:
                    logger.info(message, *args)
                self._build_index()
                self._persist()
            logger.info("Loaded %d lessons from %s", len(self.lessons), self.memory_path)
        else:
            self._bootstrap_from_seed()

    def _persist(self) -> None:
        os.makedirs(os.path.dirname(self.memory_path), exist_ok=True)
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(self.lessons, f, indent=2, ensure_ascii=False)
        if self.index is not None:
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            np.save(self.index_path, self.index)
        elif os.path.exists(self.index_path):
            os.remove(self.index_path)

    def _bootstrap_from_seed(self) -> None:
        if os.path.exists(self.seed_path):
            with open(self.seed_path, "r", encoding="utf-8") as f:
                seed = json.load(f)
            self.lessons = seed
            self._build_index()
            self._persist()
            logger.info("Bootstrapped memory from %s (%d lessons)", self.seed_path, len(self.lessons))
        else:
            self.lessons = []
            self.index = None
            logger.warning("No seed file found; starting with empty memory.")

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if not self.client:
            logger.debug("No API client; skipping embedding computation.")
            return []
        embeddings = []
        try:
            for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                chunk = texts[start:start + EMBEDDING_BATCH_SIZE]
                resp = self.client.embeddings.create(model=EMBEDDING_MODEL, input=chunk)
                chunk_embeddings = [d.embedding for d in resp.data]
                if len(chunk_embeddings) != len(chunk):
                    logger.error(
                        "Embedding batch returned %d vectors for %d texts.",
                        len(chunk_embeddings),
                        len(chunk),
                    )
                    return []
                embeddings.extend(chunk_embeddings)
            return embeddings
        except Exception as exc:
            logger.error("Embedding batch failed: %s", exc)
            return []

    def _embed_single(self, text: str) -> Optional[List[float]]:
        embs = self._embed_batch([text])
        return embs[0] if embs else None

    def _build_index(self) -> None:
        if not self.lessons:
            self.index = None
            return
        texts = [l["lesson_text"] for l in self.lessons]
        embeddings = self._embed_batch(texts)
        if embeddings:
            self.index = np.array(embeddings, dtype=np.float32)
        else:
            self.index = None

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _retrieve_relevant_lexical(self, query: str, top_k: int) -> List[Dict]:
        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return []

        scored = []
        for lesson in self.lessons:
            lesson_tokens = set(_tokenize(lesson.get("lesson_text", "")))
            if not lesson_tokens:
                continue
            overlap = query_tokens & lesson_tokens
            if not overlap:
                continue
            score = len(overlap) / len(query_tokens | lesson_tokens)
            scored.append((score, lesson))

        results = []
        for score, lesson in sorted(scored, key=lambda item: item[0], reverse=True)[:top_k]:
            result = lesson.copy()
            result["similarity_score"] = float(score)
            result["retrieval_method"] = "lexical"
            results.append(result)
        return results

    def retrieve_relevant(self, query: str, top_k: int = 3) -> List[Dict]:
        """Return top-k lessons ranked by cosine similarity to the query embedding."""
        if len(self.lessons) == 0:
            return []
        if self.index is None:
            return self._retrieve_relevant_lexical(query, top_k)
        if self.index.shape[0] != len(self.lessons):
            logger.warning(
                "Skipping vector retrieval: memory index has %d vectors for %d lessons.",
                self.index.shape[0],
                len(self.lessons),
            )
            return self._retrieve_relevant_lexical(query, top_k)

        query_emb = self._embed_single(query)
        if query_emb is None:
            return self._retrieve_relevant_lexical(query, top_k)

        query_vec = np.array(query_emb, dtype=np.float32).reshape(1, -1)
        if self.index.shape[1] != query_vec.shape[1]:
            logger.warning(
                "Skipping vector retrieval: index dim %d does not match query dim %d.",
                self.index.shape[1],
                query_vec.shape[1],
            )
            return self._retrieve_relevant_lexical(query, top_k)

        norms = np.linalg.norm(self.index, axis=1)
        q_norm = np.linalg.norm(query_vec)
        if q_norm == 0 or np.any(norms == 0):
            return []

        similarities = np.dot(self.index, query_vec.T).flatten() / (norms * q_norm)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            lesson = self.lessons[int(idx)].copy()
            lesson["similarity_score"] = float(similarities[idx])
            results.append(lesson)
        return results

    def format_for_prompt(self, lessons: List[Dict]) -> str:
        if not lessons:
            return ""
        parts = ["## Relevant Past Lessons (from persistent memory):\n"]
        for lesson in lessons:
            parts.append(
                f"- [{lesson['lesson_id']}] {lesson['lesson_text']} "
                f"(confidence: {lesson['confidence_score']})"
            )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Writing + forgetting
    # ------------------------------------------------------------------
    def add_lesson(
        self,
        lesson_text: str,
        category: str,
        confidence_score: float,
        source_scenario: str,
    ) -> str:
        normalized_text = _normalize_lesson_text(lesson_text)
        for lesson in self.lessons:
            if _normalize_lesson_text(lesson.get("lesson_text", "")) == normalized_text:
                lesson.update(
                    {
                        "category": category,
                        "confidence_score": confidence_score,
                        "source_scenario": source_scenario,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "session_age": 0,
                    }
                )
                self._persist()
                return lesson["lesson_id"]

        # Increment age for all existing lessons
        for lesson in self.lessons:
            lesson["session_age"] = lesson.get("session_age", 0) + 1

        lesson_id = self._next_lesson_id()
        lesson = {
            "lesson_id": lesson_id,
            "lesson_text": lesson_text,
            "category": category,
            "confidence_score": confidence_score,
            "source_scenario": source_scenario,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session_age": 0,
        }
        self.lessons.append(lesson)

        if self.index is not None and self.index.shape[0] != len(self.lessons) - 1:
            logger.warning("Discarding stale memory index before adding new lesson.")
            self.index = None

        embedding = self._embed_single(lesson_text)
        if embedding is not None:
            new_vec = np.array(embedding, dtype=np.float32).reshape(1, -1)
            if self.index is None:
                self.index = new_vec
            else:
                self.index = np.vstack([self.index, new_vec])
        else:
            # A partial index is worse than no index; lexical retrieval remains available.
            self.index = None

        self._apply_forgetting()
        self._persist()
        return lesson_id

    def _next_lesson_id(self) -> str:
        max_id = 0
        all_lessons = list(self.lessons)
        if os.path.exists(self.archive_path):
            try:
                with open(self.archive_path, "r", encoding="utf-8") as f:
                    archived = json.load(f)
                if isinstance(archived, list):
                    all_lessons.extend(archived)
            except Exception as exc:
                logger.warning("Unable to inspect memory archive for next id: %s", exc)

        for lesson in all_lessons:
            match = re.fullmatch(r"mem_(\d+)", str(lesson.get("lesson_id", "")))
            if match:
                max_id = max(max_id, int(match.group(1)))
        return f"mem_{max_id + 1:03d}"

    def _apply_forgetting(self) -> None:
        to_archive = []
        to_keep = []
        keep_indices = []

        for i, lesson in enumerate(self.lessons):
            if lesson.get("confidence_score", 1.0) < 0.3 or lesson.get("session_age", 0) > 10:
                to_archive.append(lesson)
            else:
                to_keep.append(lesson)
                keep_indices.append(i)

        if to_archive:
            archive = []
            if os.path.exists(self.archive_path):
                with open(self.archive_path, "r", encoding="utf-8") as f:
                    archive = json.load(f)
            archive.extend(to_archive)
            os.makedirs(os.path.dirname(self.archive_path), exist_ok=True)
            with open(self.archive_path, "w", encoding="utf-8") as f:
                json.dump(archive, f, indent=2, ensure_ascii=False)

            self.lessons = to_keep
            if self.index is not None:
                if self.index.shape[0] == len(to_keep) + len(to_archive):
                    self.index = self.index[keep_indices]
                else:
                    logger.warning("Memory index changed unexpectedly; rebuilding.")
                    self._build_index()
            logger.info(
                "Archived %d lessons; %d active remain.", len(to_archive), len(self.lessons)
            )


def _tokenize(text: str) -> List[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9_]+", text.lower())
        if len(token) > 2 and token not in STOP_WORDS
    ]


def _normalize_lesson_text(text: str) -> str:
    return " ".join(text.split()).casefold()
