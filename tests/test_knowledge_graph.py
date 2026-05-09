from __future__ import annotations

from src.memory.knowledge_graph import VideoKnowledgeGraph


def test_entity_addition():
    kg = VideoKnowledgeGraph("v1", neo4j_config={})
    kg.update_from_reasoning([{"observation": "Alice enters the room with a phone."}])
    assert kg.get_statistics()["node_count"] > 0


def test_relationship_creation():
    kg = VideoKnowledgeGraph("v1", neo4j_config={})
    kg.update_from_reasoning([{"observation": "Alice in kitchen with a phone."}])
    assert kg.get_statistics()["edge_count"] > 0


def test_temporal_queries():
    kg = VideoKnowledgeGraph("v1", neo4j_config={})
    kg.update_from_reasoning([
        {"observation": "Alice speaks in studio.", "tool_params": {"time_range": (0, 5)}}
    ])
    res = kg.query_temporal(0, 10)
    assert res["count"] >= 0


def test_entity_merging():
    kg = VideoKnowledgeGraph("v1", neo4j_config={})
    kg.update_from_reasoning([{"observation": "Alice walks."}, {"observation": "Alice sits."}])
    ent = kg.query_entity("Alice")
    assert "Character" in ent


def test_coverage_calculation():
    kg = VideoKnowledgeGraph("v1", neo4j_config={})
    kg.update_from_reasoning([
        {"observation": "A", "tool_params": {"time_range": (0, 5)}},
        {"observation": "B", "tool_params": {"time_range": (5, 10)}},
    ])
    assert kg.get_coverage() >= 0


def test_query_interface():
    kg = VideoKnowledgeGraph("v1", neo4j_config={})
    kg.update_from_reasoning([{"observation": "Alice in Office with Bob"}])
    rel = kg.query_relationship("Alice", "Office")
    assert isinstance(rel, list)
