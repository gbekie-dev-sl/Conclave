import json
import os
import tempfile
import unittest

from src.memory_engine import MemoryEngine


class MemoryEngineTests(unittest.TestCase):
    def test_lexical_retrieval_works_without_api_or_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.environ.get("CONCLAVE_DATA_DIR")
            os.environ["CONCLAVE_DATA_DIR"] = tmp
            try:
                seed = [
                    {
                        "lesson_id": "mem_001",
                        "lesson_text": "NCCL timeout increases can mask checkpoint latency root causes.",
                        "category": "operational",
                        "confidence_score": 0.9,
                        "source_scenario": "seed",
                        "timestamp": "2026-01-01T00:00:00Z",
                        "session_age": 0,
                    }
                ]
                with open(os.path.join(tmp, "seed_memory.json"), "w", encoding="utf-8") as f:
                    json.dump(seed, f)

                engine = MemoryEngine(enable_api=False)
                results = engine.retrieve_relevant("checkpoint NCCL timeout", top_k=1)

                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["lesson_id"], "mem_001")
                self.assertEqual(results[0]["retrieval_method"], "lexical")
            finally:
                if previous is None:
                    os.environ.pop("CONCLAVE_DATA_DIR", None)
                else:
                    os.environ["CONCLAVE_DATA_DIR"] = previous

    def test_add_lesson_discards_incomplete_vector_index_without_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.environ.get("CONCLAVE_DATA_DIR")
            os.environ["CONCLAVE_DATA_DIR"] = tmp
            try:
                with open(os.path.join(tmp, "seed_memory.json"), "w", encoding="utf-8") as f:
                    json.dump([], f)

                engine = MemoryEngine(enable_api=False)
                lesson_id = engine.add_lesson(
                    "Async checkpointing prevents storage latency from stalling training.",
                    category="operational",
                    confidence_score=0.8,
                    source_scenario="test",
                )

                self.assertEqual(lesson_id, "mem_001")
                self.assertIsNone(engine.index)
                self.assertFalse(os.path.exists(os.path.join(tmp, "session_memory_index.npy")))
            finally:
                if previous is None:
                    os.environ.pop("CONCLAVE_DATA_DIR", None)
                else:
                    os.environ["CONCLAVE_DATA_DIR"] = previous


if __name__ == "__main__":
    unittest.main()
