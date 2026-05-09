from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import dvd.config as config
from dvd.dvd_core import DVDCoreAgent
from dvd.utils import extract_answer, is_placeholder_answer

from src.agent.metrics_tracker import QueryMetricsTracker
from src.memory.episodic_memory import EpisodicMemory
from src.memory.knowledge_graph import VideoKnowledgeGraph
from src.memory.pattern_learning import PatternLearner


LOGGER = logging.getLogger(__name__)


class MemoryAugmentedDVD:
    """Wrapper around DVDCoreAgent that adds optional memory layers."""

    def __init__(self, video_db_path: str, video_caption_path: str, max_iterations: int):
        self.base_agent = DVDCoreAgent(video_db_path, video_caption_path, max_iterations)

        self.memory_enabled = getattr(config, "MEMORY_ENABLED", False)
        self.episodic_enabled = getattr(config, "EPISODIC_MEMORY_ENABLED", False)
        self.pattern_enabled = getattr(config, "PATTERN_LEARNING_ENABLED", False)
        self.kg_enabled = getattr(config, "KNOWLEDGE_GRAPH_ENABLED", False)

        self.exact_threshold = getattr(config, "MEMORY_EXACT_THRESHOLD", 0.95)
        self.similar_threshold = getattr(config, "MEMORY_SIMILAR_THRESHOLD", 0.75)

        self.episodic_memory: Optional[EpisodicMemory] = None
        self.pattern_learner: Optional[PatternLearner] = None
        self.knowledge_graph: Optional[VideoKnowledgeGraph] = None

        if self.memory_enabled and self.episodic_enabled:
            try:
                self.episodic_memory = EpisodicMemory(
                    db_config={
                        "host": os.getenv("POSTGRES_HOST", ""),
                        "port": int(os.getenv("POSTGRES_PORT", "5432")),
                        "dbname": os.getenv("POSTGRES_DB", ""),
                        "user": os.getenv("POSTGRES_USER", ""),
                        "password": os.getenv("POSTGRES_PASSWORD", ""),
                    },
                    index_path=getattr(config, "MEMORY_FAISS_INDEX_PATH", "./video_database/memory/faiss.index"),
                    metadata_path=getattr(config, "MEMORY_METADATA_PATH", "./video_database/memory/episodes.jsonl"),
                    exact_threshold=self.exact_threshold,
                    similar_threshold=self.similar_threshold,
                )
            except Exception as exc:
                LOGGER.warning("Failed to initialize episodic memory: %s", exc)

        if self.memory_enabled and self.pattern_enabled:
            try:
                self.pattern_learner = PatternLearner(min_support=getattr(config, "PATTERN_MIN_SUPPORT", 10))
            except Exception as exc:
                LOGGER.warning("Failed to initialize pattern learner: %s", exc)

        if self.memory_enabled and self.kg_enabled:
            try:
                self.knowledge_graph = VideoKnowledgeGraph(
                    video_id=os.path.basename(os.path.dirname(video_db_path)),
                    neo4j_config={
                        "uri": os.getenv("NEO4J_URI", ""),
                        "user": os.getenv("NEO4J_USER", ""),
                        "password": os.getenv("NEO4J_PASSWORD", ""),
                    },
                    confidence_threshold=getattr(config, "KNOWLEDGE_GRAPH_CONFIDENCE_THRESHOLD", 0.8),
                )
            except Exception as exc:
                LOGGER.warning("Failed to initialize knowledge graph: %s", exc)

        self.metrics = QueryMetricsTracker(
            output_path=getattr(config, "METRICS_OUTPUT_PATH", "./video_database/memory/metrics.jsonl")
        )

    def _run_base(self, question: str) -> List[Dict[str, Any]]:
        return self.base_agent.run(question)

    def _run_with_pattern(self, question: str, pattern) -> List[Dict[str, Any]]:
        guided_question = (
            f"{question}\n\n"
            f"Reasoning hint: A historically successful strategy is tool sequence "
            f"{pattern.tool_sequence}. Follow it only if observations support it."
        )
        return self.base_agent.run(guided_question)

    def answer_query(self, query: str, video_id: str) -> Dict[str, Any]:
        start = time.perf_counter()
        baseline_cost = 1.0
        baseline_latency = 2.0

        if not self.memory_enabled:
            msgs = self._run_base(query)
            answer = extract_answer(msgs[-1]) if msgs else None
            latency = time.perf_counter() - start
            self.metrics.log("novel", "reasoning", 1.0, latency, baseline_cost, baseline_latency)
            return {"answer": answer, "messages": msgs, "source": "reasoning", "latency": latency}

        memory_result = []
        if self.episodic_memory is not None:
            try:
                memory_result = self.episodic_memory.search(query, video_id, top_k=5)
            except Exception as exc:
                LOGGER.warning("Memory lookup failed, fallback to base: %s", exc)

        if memory_result and memory_result[0].similarity >= self.exact_threshold:
            top = memory_result[0]
            cached_answer = (top.answer or "").strip()
            # Guard against stale/empty cache entries; fall back to reasoning path.
            if cached_answer and not is_placeholder_answer(cached_answer):
                latency = time.perf_counter() - start
                self.metrics.log("exact", "cache", 0.01, latency, baseline_cost, baseline_latency)
                return {
                    "answer": cached_answer,
                    "messages": [],
                    "source": "cache",
                    "similarity": top.similarity,
                    "episode_id": top.episode_id,
                    "latency": latency,
                }

        pattern = None
        if self.pattern_learner is not None:
            try:
                pattern = self.pattern_learner.match_pattern(query)
            except Exception as exc:
                LOGGER.warning("Pattern match failed: %s", exc)

        # Trigger pattern if it exists and:
        # 1. Memory result is similar (original logic) OR
        # 2. Pattern has good confidence even without memory match (new logic)
        use_pattern = (
            pattern is not None
            and (
                (memory_result and memory_result[0].similarity >= self.similar_threshold)
                or pattern.confidence >= 0.6  # Use pattern with decent confidence
            )
        )

        if use_pattern:
            msgs = self._run_with_pattern(query, pattern)
            source = "pattern"
            qtype = "similar"
            est_cost = 0.5
        else:
            msgs = self._run_base(query)
            source = "reasoning"
            qtype = "novel"
            est_cost = 1.0

        answer = extract_answer(msgs[-1]) if msgs else None
        # Ensure answer is a string, not None
        answer_str = str(answer) if answer is not None else ""
        latency = time.perf_counter() - start

        reasoning_trace = []
        for m in msgs or []:
            if m.get("role") == "tool":
                reasoning_trace.append(
                    {
                        "tool_used": m.get("name"),
                        "tool_params": {},
                        "observation": m.get("content", ""),
                    }
                )

        if self.episodic_memory is not None and answer_str and not is_placeholder_answer(answer_str):
            try:
                self.episodic_memory.save(
                    query=query,
                    reasoning_trace=reasoning_trace,
                    answer=answer_str,
                    metadata={
                        "video_id": video_id,
                        "cost": est_cost,
                        "time": latency,
                        "confidence": 1.0,
                        "source": source,
                    },
                )
            except Exception as exc:
                LOGGER.warning("Memory save failed: %s", exc)

        if self.pattern_learner is not None and pattern is not None:
            try:
                self.pattern_learner.update_pattern(pattern.pattern_id, True, est_cost, latency)
            except Exception as exc:
                LOGGER.warning("Pattern update failed: %s", exc)

        if self.pattern_learner is not None:
            try:
                # Incrementally learn from this episode
                self.pattern_learner.learn_from_episode(
                    query=query,
                    reasoning_trace=reasoning_trace,
                    success=True,
                    cost=est_cost,
                    time_spent=latency
                )
            except Exception as exc:
                LOGGER.warning("Pattern learning failed: %s", exc)

        if self.knowledge_graph is not None:
            try:
                self.knowledge_graph.update_from_reasoning(reasoning_trace)
            except Exception as exc:
                LOGGER.warning("Knowledge graph update failed: %s", exc)

        self.metrics.log(qtype, source, est_cost, latency, baseline_cost, baseline_latency)
        return {
            "answer": answer_str,
            "messages": msgs,
            "source": source,
            "latency": latency,
        }

    def run(self, question: str) -> List[Dict[str, Any]]:
        # Backward compatibility entry point for existing callers.
        video_id = os.getenv("DVD_DEFAULT_VIDEO_ID", "unknown")
        return self.answer_query(question, video_id).get("messages", [])
