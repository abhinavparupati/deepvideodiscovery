from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

try:
    import psycopg2
    from psycopg2.pool import SimpleConnectionPool
except Exception:  # pragma: no cover
    psycopg2 = None  # type: ignore
    SimpleConnectionPool = None  # type: ignore


LOGGER = logging.getLogger(__name__)


@dataclass
class EpisodicSearchResult:
    episode_id: str
    similarity: float
    query: str
    answer: str
    metadata: Dict[str, Any]


class EpisodicMemory:
    """Store and retrieve query-reasoning-answer episodes.

    The class prefers FAISS + PostgreSQL for scale, but gracefully falls back
    to local JSONL metadata if PostgreSQL is not available.
    """

    def __init__(
        self,
        db_config: Dict[str, Any],
        index_path: str,
        metadata_path: Optional[str] = None,
        exact_threshold: float = 0.95,
        similar_threshold: float = 0.75,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.db_config = db_config
        self.index_path = index_path
        self.metadata_path = metadata_path or os.path.join(
            os.path.dirname(index_path), "episodes.jsonl"
        )
        self.exact_threshold = exact_threshold
        self.similar_threshold = similar_threshold
        self.model_name = model_name
        self._lock = threading.RLock()

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)

        self._pool = self._init_postgres_pool(db_config)
        self._model = self._init_embedding_model(model_name)
        self._dim = 384  # all-MiniLM-L6-v2 output dimension
        self._index = self._init_faiss_index()
        self._id_map: List[str] = []
        self._episodes: Dict[str, Dict[str, Any]] = {}
        self._stats = {"queries": 0, "hits": 0, "exact_hits": 0, "similar_hits": 0}

        self._ensure_schema()
        self._load_local_metadata()

    def _init_postgres_pool(self, db_config: Dict[str, Any]):
        if SimpleConnectionPool is None:
            LOGGER.warning("psycopg2 unavailable; using JSONL metadata fallback.")
            return None
        required = ["host", "port", "dbname", "user", "password"]
        if not all(k in db_config and db_config[k] for k in required):
            LOGGER.info("Incomplete DB config; using JSONL metadata fallback.")
            return None
        try:
            return SimpleConnectionPool(1, 8, **db_config)
        except Exception as exc:
            LOGGER.warning("Failed to create PostgreSQL pool: %s", exc)
            return None

    def _init_embedding_model(self, model_name: str):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is required for EpisodicMemory")
        return SentenceTransformer(model_name)

    def _init_faiss_index(self):
        if faiss is None:
            raise RuntimeError("faiss-cpu is required for EpisodicMemory")
        if os.path.exists(self.index_path):
            try:
                return faiss.read_index(self.index_path)
            except Exception as exc:
                LOGGER.warning("Failed to load FAISS index, recreating: %s", exc)
        return faiss.IndexFlatL2(self._dim)

    def _ensure_schema(self) -> None:
        if self._pool is None:
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS episodes (
                        id TEXT PRIMARY KEY,
                        video_id TEXT NOT NULL,
                        query TEXT NOT NULL,
                        query_embedding_id BIGINT,
                        answer TEXT NOT NULL,
                        confidence DOUBLE PRECISION,
                        cost DOUBLE PRECISION,
                        time DOUBLE PRECISION,
                        metadata JSONB,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reasoning_traces (
                        id BIGSERIAL PRIMARY KEY,
                        episode_id TEXT REFERENCES episodes(id) ON DELETE CASCADE,
                        step_number INT,
                        tool_used TEXT,
                        tool_params JSONB,
                        observation TEXT,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    """
                )
            conn.commit()
        finally:
            self._pool.putconn(conn)

    def _load_local_metadata(self) -> None:
        if not os.path.exists(self.metadata_path):
            return
        with self._lock:
            with open(self.metadata_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    eid = row["id"]
                    self._episodes[eid] = row
                    self._id_map.append(eid)

    def _persist_local_metadata(self, row: Dict[str, Any]) -> None:
        with open(self.metadata_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _encode(self, text: str) -> np.ndarray:
        emb = self._model.encode([text], normalize_embeddings=True)
        return np.array(emb, dtype=np.float32)

    def _insert_postgres(
        self,
        row: Dict[str, Any],
        reasoning_trace: List[Dict[str, Any]],
        embedding_id: int,
    ) -> None:
        if self._pool is None:
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO episodes (id, video_id, query, query_embedding_id, answer, confidence, cost, time, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        row["id"],
                        row["video_id"],
                        row["query"],
                        embedding_id,
                        row["answer"],
                        row.get("confidence"),
                        row.get("cost"),
                        row.get("time"),
                        json.dumps(row.get("metadata", {})),
                    ),
                )
                trace_rows = []
                for i, step in enumerate(reasoning_trace):
                    trace_rows.append(
                        (
                            row["id"],
                            i,
                            step.get("tool_used"),
                            json.dumps(step.get("tool_params", {})),
                            step.get("observation", ""),
                        )
                    )
                if trace_rows:
                    cur.executemany(
                        """
                        INSERT INTO reasoning_traces (episode_id, step_number, tool_used, tool_params, observation)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        trace_rows,
                    )
            conn.commit()
        finally:
            self._pool.putconn(conn)

    def save(
        self,
        query: str,
        reasoning_trace: List[Dict[str, Any]],
        answer: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        metadata = metadata or {}
        video_id = metadata.get("video_id", "unknown")
        episode_id = metadata.get("episode_id", str(uuid.uuid4()))
        embedding = self._encode(query)

        row = {
            "id": episode_id,
            "video_id": video_id,
            "query": query,
            "answer": answer,
            "confidence": metadata.get("confidence", 1.0),
            "cost": metadata.get("cost", 0.0),
            "time": metadata.get("time", 0.0),
            "metadata": metadata,
            "reasoning_trace": reasoning_trace,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock:
            self._index.add(embedding)
            embedding_id = self._index.ntotal - 1
            self._id_map.append(episode_id)
            self._episodes[episode_id] = row
            self._persist_local_metadata(row)
            self._insert_postgres(row, reasoning_trace, embedding_id)
            faiss.write_index(self._index, self.index_path)

        return episode_id

    def save_batch(self, records: Iterable[Dict[str, Any]]) -> List[str]:
        ids: List[str] = []
        for record in records:
            ids.append(
                self.save(
                    query=record["query"],
                    reasoning_trace=record.get("reasoning_trace", []),
                    answer=record["answer"],
                    metadata=record.get("metadata", {}),
                )
            )
        return ids

    def search(self, query_text: str, video_id: str, top_k: int = 5) -> List[EpisodicSearchResult]:
        with self._lock:
            self._stats["queries"] += 1
            if self._index.ntotal == 0:
                return []
            q = self._encode(query_text)
            distances, indices = self._index.search(q, min(top_k, self._index.ntotal))

            results: List[EpisodicSearchResult] = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(self._id_map):
                    continue
                eid = self._id_map[idx]
                ep = self._episodes.get(eid)
                if ep is None or ep.get("video_id") != video_id:
                    continue
                similarity = float(1.0 / (1.0 + dist))
                results.append(
                    EpisodicSearchResult(
                        episode_id=eid,
                        similarity=similarity,
                        query=ep["query"],
                        answer=ep["answer"],
                        metadata=ep.get("metadata", {}),
                    )
                )

            if results:
                self._stats["hits"] += 1
                best = results[0]
                if best.similarity >= self.exact_threshold:
                    self._stats["exact_hits"] += 1
                elif best.similarity >= self.similar_threshold:
                    self._stats["similar_hits"] += 1

            return results

    def get_by_id(self, episode_id: str) -> Optional[Dict[str, Any]]:
        return self._episodes.get(episode_id)

    def get_stats(self, video_id: Optional[str] = None) -> Dict[str, Any]:
        video_count = len(
            [ep for ep in self._episodes.values() if video_id is None or ep.get("video_id") == video_id]
        )
        queries = self._stats["queries"]
        hits = self._stats["hits"]
        hit_rate = hits / queries if queries else 0.0
        return {
            "episodes": video_count,
            "queries": queries,
            "hits": hits,
            "hit_rate": hit_rate,
            "exact_hits": self._stats["exact_hits"],
            "similar_hits": self._stats["similar_hits"],
        }

    def close(self) -> None:
        if self._pool is not None:
            self._pool.closeall()
