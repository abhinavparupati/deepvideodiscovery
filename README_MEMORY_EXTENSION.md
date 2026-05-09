# Memory-Augmented Deep Video Discovery

This extension adds three memory layers on top of the baseline DVD agent.

## New Components

1. Episodic memory:
- Stores query, reasoning trace, answer, cost, and latency.
- Uses embeddings and FAISS for semantic retrieval.
- Uses PostgreSQL when available for durable metadata.
- Falls back to local JSONL storage if PostgreSQL is unavailable.

2. Pattern learning:
- Clusters historical queries.
- Learns high-performing tool sequences.
- Recommends strategy templates for similar incoming questions.

3. Knowledge graph:
- Tracks entities, events, locations, and relationships over time.
- Uses Neo4j when available.
- Falls back to local in-memory graph for development.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment:
- Copy `.env.template` to `.env`.
- Fill API keys and DB connection values.

3. Start databases:
```bash
docker compose up -d
```

4. Run baseline:
```bash
python local_run.py <video_url> <question>
```

5. Run memory-augmented path (example evaluator):
```bash
python evaluation/benchmark_runner.py --dataset lvbench --num_queries 100 --scenario realistic --output results/
```

## Feature Flags

- `DVD_MEMORY_ENABLED`
- `DVD_EPISODIC_MEMORY_ENABLED`
- `DVD_PATTERN_LEARNING_ENABLED`
- `DVD_KNOWLEDGE_GRAPH_ENABLED`

Disabling all flags preserves baseline behavior.

## Architecture

1. `src/agent/memory_augmented_agent.py` wraps `DVDCoreAgent` behavior.
2. `src/memory/episodic_memory.py` handles semantic lookup/save.
3. `src/memory/pattern_learning.py` handles strategy mining.
4. `src/memory/knowledge_graph.py` captures structured facts.
5. `src/agent/metrics_tracker.py` records source/cost/time savings.

## Notes

- External services are optional in development mode.
- If FAISS, PostgreSQL, or Neo4j are missing, the extension falls back safely.
- All fallbacks are logged so behavior is transparent.
