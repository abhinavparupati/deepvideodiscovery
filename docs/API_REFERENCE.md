# API Reference: Memory-Augmented DVD

## Quick Start

```python
from src.agent.memory_augmented_agent import MemoryAugmentedDVD

agent = MemoryAugmentedDVD(
    video_db_path="video_database/PQFQ-3d2J-8/database.json",
    video_caption_path="video_database/PQFQ-3d2J-8/captions/captions.json",
    max_iterations=6,
)
result = agent.answer_query("What color is the car?", video_id="PQFQ-3d2J-8")
print(result["answer"])
```

## Core Classes

### `EpisodicMemory`
File: `src/memory/episodic_memory.py`

Constructor:
- `db_config: Dict[str, Any]`
- `index_path: str`
- `metadata_path: Optional[str] = None`
- `exact_threshold: float = 0.95`
- `similar_threshold: float = 0.75`

Methods:
- `search(query_text, video_id, top_k=5) -> List[EpisodicSearchResult]`
- `save(query, reasoning_trace, answer, metadata) -> str`
- `save_batch(records) -> List[str]`
- `get_by_id(episode_id) -> Optional[Dict[str, Any]]`
- `get_stats(video_id=None) -> Dict[str, Any]`
- `close() -> None`

### `PatternLearner`
File: `src/memory/pattern_learning.py`

Constructor:
- `min_support: int = 10`
- `k_clusters: int = 15`
- `ema_alpha: float = 0.2`

Methods:
- `analyze_traces(traces_list) -> Dict[str, LearnedPattern]`
- `match_pattern(query) -> Optional[LearnedPattern]`
- `update_pattern(pattern_id, success, cost, time_spent) -> None`
- `get_pattern_stats() -> Dict[str, Any]`
- `save_patterns(filepath) -> None`
- `load_patterns(filepath) -> None`

### `VideoKnowledgeGraph`
File: `src/memory/knowledge_graph.py`

Constructor:
- `video_id: str`
- `neo4j_config: Dict[str, str]`
- `confidence_threshold: float = 0.8`

Methods:
- `update_from_reasoning(reasoning_trace) -> Dict[str, Any]`
- `query_entity(entity_name) -> Dict[str, Any]`
- `query_temporal(start_time, end_time) -> Dict[str, Any]`
- `query_relationship(entity1, entity2) -> List[Dict[str, Any]]`
- `get_coverage() -> float`
- `export_graph() -> Dict[str, Any]`
- `get_statistics() -> Dict[str, Any]`
- `rollback_last_update() -> None`

### `MemoryAugmentedDVD`
File: `src/agent/memory_augmented_agent.py`

Constructor:
- `video_db_path: str`
- `video_caption_path: str`
- `max_iterations: int`

Methods:
- `answer_query(query, video_id) -> Dict[str, Any]`
- `run(question) -> List[Dict[str, Any]]`

### `QueryMetricsTracker`
File: `src/agent/metrics_tracker.py`

Methods:
- `log(query_type, memory_source, cost, latency, baseline_cost, baseline_latency) -> None`
- `summary() -> Dict[str, float]`

## Configuration Reference

Configured in `dvd/config.py`, mostly environment-driven:
- `MEMORY_ENABLED`
- `EPISODIC_MEMORY_ENABLED`
- `PATTERN_LEARNING_ENABLED`
- `KNOWLEDGE_GRAPH_ENABLED`
- `MEMORY_EXACT_THRESHOLD`
- `MEMORY_SIMILAR_THRESHOLD`
- `MEMORY_FAISS_INDEX_PATH`
- `MEMORY_METADATA_PATH`
- `PATTERN_MIN_SUPPORT`
- `KNOWLEDGE_GRAPH_CONFIDENCE_THRESHOLD`
- `METRICS_OUTPUT_PATH`

## Error Handling Guide

1. Missing FAISS model:
- Symptom: `RuntimeError` on `EpisodicMemory` init.
- Fix: install `faiss-cpu==1.7.4`.

2. Missing sentence-transformers:
- Symptom: `RuntimeError` in memory/pattern modules.
- Fix: install `sentence-transformers==2.2.2`.

3. PostgreSQL unavailable:
- Behavior: falls back to local JSONL metadata.
- Action: start DB via `docker compose up -d`.

4. Neo4j unavailable:
- Behavior: falls back to in-memory graph.
- Action: set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`.

## Performance Tuning

1. Increase `PATTERN_MIN_SUPPORT` to reduce noisy patterns.
2. Batch memory writes using `save_batch` for offline ingestion.
3. Use higher FAISS persistence frequency only in batch mode.
4. Keep Neo4j writes asynchronous for production-scale workloads.
5. Track cost and latency with `QueryMetricsTracker` before changing thresholds.
