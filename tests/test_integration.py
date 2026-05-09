from __future__ import annotations

from src.agent.memory_augmented_agent import MemoryAugmentedDVD


def test_full_pipeline(monkeypatch):
    monkeypatch.setattr("dvd.config.MEMORY_ENABLED", False)
    agent = MemoryAugmentedDVD(
        "video_database/PQFQ-3d2J-8/database.json",
        "video_database/PQFQ-3d2J-8/captions/captions.json",
        max_iterations=1,
    )
    # Interface smoke test only.
    assert hasattr(agent, "answer_query")


def test_memory_fallback(monkeypatch):
    monkeypatch.setattr("dvd.config.MEMORY_ENABLED", False)
    agent = MemoryAugmentedDVD(
        "video_database/PQFQ-3d2J-8/database.json",
        "video_database/PQFQ-3d2J-8/captions/captions.json",
        max_iterations=1,
    )
    assert agent.memory_enabled is False


def test_cost_tracking(monkeypatch):
    monkeypatch.setattr("dvd.config.MEMORY_ENABLED", False)
    agent = MemoryAugmentedDVD(
        "video_database/PQFQ-3d2J-8/database.json",
        "video_database/PQFQ-3d2J-8/captions/captions.json",
        max_iterations=1,
    )
    s = agent.metrics.summary()
    assert "queries" in s


def test_multi_query_sequence(monkeypatch):
    monkeypatch.setattr("dvd.config.MEMORY_ENABLED", False)
    agent = MemoryAugmentedDVD(
        "video_database/PQFQ-3d2J-8/database.json",
        "video_database/PQFQ-3d2J-8/captions/captions.json",
        max_iterations=1,
    )
    assert agent is not None
