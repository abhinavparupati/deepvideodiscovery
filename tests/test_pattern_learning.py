from __future__ import annotations

import tempfile

import pytest

from src.memory.pattern_learning import PatternLearner


@pytest.fixture
def learner(monkeypatch):
    class DummyModel:
        def encode(self, texts, normalize_embeddings=True):
            return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr("src.memory.pattern_learning.SentenceTransformer", lambda name: DummyModel())
    return PatternLearner(min_support=2, k_clusters=2)


def test_pattern_discovery(learner):
    traces = [
        {"query": "How many cars are there", "reasoning_trace": [{"tool_used": "global_browse_tool"}], "success": True, "cost": 1, "time": 2},
        {"query": "Count the cars", "reasoning_trace": [{"tool_used": "global_browse_tool"}], "success": True, "cost": 1, "time": 2},
    ]
    patterns = learner.analyze_traces(traces)
    assert len(patterns) >= 1


def test_pattern_matching(learner):
    test_pattern_discovery(learner)
    p = learner.match_pattern("How many vehicles")
    assert p is not None


def test_pattern_update(learner):
    test_pattern_discovery(learner)
    pid = next(iter(learner.patterns.keys()))
    before = learner.patterns[pid].usage_count
    learner.update_pattern(pid, True, 0.5, 0.2)
    assert learner.patterns[pid].usage_count == before + 1


def test_cold_start(monkeypatch):
    class DummyModel:
        def encode(self, texts, normalize_embeddings=True):
            return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr("src.memory.pattern_learning.SentenceTransformer", lambda name: DummyModel())
    l = PatternLearner(min_support=10)
    assert l.analyze_traces([]) == {}


def test_pattern_merging(learner):
    traces = [
        {"query": "where is Alice", "reasoning_trace": [{"tool_used": "clip_search_tool"}], "success": True, "cost": 1, "time": 2},
        {"query": "where is Alice now", "reasoning_trace": [{"tool_used": "clip_search_tool"}], "success": True, "cost": 1, "time": 2},
        {"query": "where is Alice today", "reasoning_trace": [{"tool_used": "clip_search_tool"}], "success": True, "cost": 1, "time": 2},
    ]
    learner.min_support = 1
    learner.analyze_traces(traces)
    assert len(learner.patterns) >= 1


def test_pattern_persistence(learner):
    test_pattern_discovery(learner)
    with tempfile.TemporaryDirectory() as td:
        path = f"{td}/patterns.json"
        learner.save_patterns(path)
        fresh = PatternLearner(min_support=2)
        fresh.model = learner.model
        fresh.load_patterns(path)
        assert len(fresh.patterns) >= 1
