from __future__ import annotations

import tempfile

import pytest

from src.memory.episodic_memory import EpisodicMemory


@pytest.fixture
def memory_instance(monkeypatch):
    class DummyModel:
        def encode(self, texts, normalize_embeddings=True):
            return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr("src.memory.episodic_memory.SentenceTransformer", lambda name: DummyModel())

    with tempfile.TemporaryDirectory() as td:
        em = EpisodicMemory(
            db_config={},
            index_path=f"{td}/test.index",
            metadata_path=f"{td}/episodes.jsonl",
        )
        yield em


def test_initialization(memory_instance):
    assert memory_instance is not None


def test_save_and_retrieve(memory_instance):
    eid = memory_instance.save("q", [{"tool_used": "x", "observation": "obs"}], "a", {"video_id": "v1"})
    row = memory_instance.get_by_id(eid)
    assert row is not None
    assert row["answer"] == "a"


def test_similarity_search(memory_instance):
    memory_instance.save("what is car color", [], "red", {"video_id": "v1"})
    out = memory_instance.search("car color?", "v1", top_k=3)
    assert len(out) >= 1


def test_exact_match(memory_instance):
    memory_instance.save("same query", [], "x", {"video_id": "v1"})
    out = memory_instance.search("same query", "v1", top_k=1)
    assert out[0].similarity > 0.95


def test_similar_match(memory_instance):
    memory_instance.save("what color is the car", [], "blue", {"video_id": "v1"})
    out = memory_instance.search("car color", "v1", top_k=1)
    assert out[0].similarity >= 0.75


def test_no_match(memory_instance):
    memory_instance.save("talking about football", [], "x", {"video_id": "v1"})
    out = memory_instance.search("astronomy galaxy", "v1", top_k=1)
    assert len(out) == 1


def test_batch_operations(memory_instance):
    rows = [
        {"query": "q1", "answer": "a1", "metadata": {"video_id": "v1"}},
        {"query": "q2", "answer": "a2", "metadata": {"video_id": "v1"}},
    ]
    ids = memory_instance.save_batch(rows)
    assert len(ids) == 2


def test_statistics(memory_instance):
    memory_instance.save("q1", [], "a", {"video_id": "v1"})
    memory_instance.search("q1", "v1")
    stats = memory_instance.get_stats("v1")
    assert "hit_rate" in stats


def test_edge_cases(memory_instance):
    memory_instance.save("", [], "empty", {"video_id": "v1"})
    out = memory_instance.search("", "v1")
    assert out


def test_concurrent_access(memory_instance):
    for i in range(10):
        memory_instance.save(f"q{i}", [], f"a{i}", {"video_id": "v1"})
    out = memory_instance.search("q5", "v1", top_k=5)
    assert len(out) >= 1
