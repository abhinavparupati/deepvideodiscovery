from __future__ import annotations

import json
import logging
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

from sklearn.cluster import KMeans


LOGGER = logging.getLogger(__name__)


@dataclass
class LearnedPattern:
    pattern_id: str
    pattern_type: str
    triggers: List[str]
    tool_sequence: List[str]
    success_rate: float
    avg_cost: float
    avg_time: float
    usage_count: int
    examples: List[str] = field(default_factory=list)
    confidence: float = 0.0


class PatternLearner:
    """Learn query-to-tool-sequence patterns from historical traces."""

    def __init__(self, min_support: int = 10, k_clusters: int = 15, ema_alpha: float = 0.2) -> None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is required for PatternLearner")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.min_support = min_support
        self.k_clusters = k_clusters
        self.ema_alpha = ema_alpha
        self.patterns: Dict[str, LearnedPattern] = {}

    def _encode(self, queries: Sequence[str]) -> np.ndarray:
        embs = self.model.encode(list(queries), normalize_embeddings=True)
        return np.array(embs, dtype=np.float32)

    def _extract_pattern_type(self, query: str) -> str:
        q = query.lower()
        if re.search(r"\bhow many|count|number of\b", q):
            return "counting"
        if re.search(r"\bwho|which person|name\b", q):
            return "identification"
        if re.search(r"\bbefore|after|when|timeline|first|last\b", q):
            return "temporal"
        if re.search(r"\bwhere|location|place\b", q):
            return "location"
        return "general"

    def _extract_triggers(self, query: str) -> List[str]:
        tokens = re.findall(r"[a-zA-Z]{3,}", query.lower())
        stop = {"what", "when", "where", "which", "does", "from", "with", "that", "this", "about"}
        unique = []
        for t in tokens:
            if t in stop or t in unique:
                continue
            unique.append(t)
            if len(unique) == 6:
                break
        return unique

    def _extract_tool_sequence(self, trace: List[Dict[str, Any]]) -> List[str]:
        tools = []
        for step in trace:
            tool_name = step.get("tool_used") or step.get("name")
            if tool_name:
                tools.append(str(tool_name))
        return tools

    def _confidence(self, usage_count: int, success_rate: float) -> float:
        support_factor = 1 - math.exp(-usage_count / max(self.min_support, 1))
        return float(max(0.0, min(1.0, support_factor * success_rate)))

    def analyze_traces(self, traces_list: List[Dict[str, Any]]) -> Dict[str, LearnedPattern]:
        # Allow pattern learning with lower support threshold (min 3 episodes instead of 10)
        effective_min_support = min(self.min_support, max(3, len(traces_list) // 3))
        if len(traces_list) < 3:
            LOGGER.info("Cold start: insufficient episodes for pattern learning (%d < 3)", len(traces_list))
            return {}

        queries = [item["query"] for item in traces_list]
        X = self._encode(queries)
        k = min(self.k_clusters, len(traces_list))
        kmeans = KMeans(n_clusters=k, random_state=7, n_init="auto")
        labels = kmeans.fit_predict(X)

        grouped: Dict[int, List[Dict[str, Any]]] = {}
        for item, label in zip(traces_list, labels):
            grouped.setdefault(int(label), []).append(item)

        for _, cluster_items in grouped.items():
            # Use effective minimum support threshold (more lenient than global minimum)
            if len(cluster_items) < max(2, effective_min_support // 2):
                continue
            tool_sequences = [tuple(self._extract_tool_sequence(it.get("reasoning_trace", []))) for it in cluster_items]
            # Sequence mining: most frequent exact tool path in the cluster.
            seq_counts: Dict[tuple, int] = {}
            for seq in tool_sequences:
                seq_counts[seq] = seq_counts.get(seq, 0) + 1
            best_seq = list(max(seq_counts, key=seq_counts.get)) if seq_counts else []

            success_values = [1.0 if it.get("success", True) else 0.0 for it in cluster_items]
            costs = [float(it.get("cost", 0.0)) for it in cluster_items]
            times = [float(it.get("time", 0.0)) for it in cluster_items]
            examples = [it["query"] for it in cluster_items[:5]]

            rep_query = cluster_items[0]["query"]
            pattern_type = self._extract_pattern_type(rep_query)
            triggers = self._extract_triggers(rep_query)
            usage_count = len(cluster_items)
            success_rate = float(np.mean(success_values))
            avg_cost = float(np.mean(costs))
            avg_time = float(np.mean(times))
            confidence = self._confidence(usage_count, success_rate)

            pid = str(uuid.uuid4())
            self.patterns[pid] = LearnedPattern(
                pattern_id=pid,
                pattern_type=pattern_type,
                triggers=triggers,
                tool_sequence=best_seq,
                success_rate=success_rate,
                avg_cost=avg_cost,
                avg_time=avg_time,
                usage_count=usage_count,
                examples=examples,
                confidence=confidence,
            )

        self._merge_similar_patterns()
        return self.patterns

    def _merge_similar_patterns(self) -> None:
        pids = list(self.patterns.keys())
        removed = set()
        for i in range(len(pids)):
            if pids[i] in removed:
                continue
            a = self.patterns[pids[i]]
            for j in range(i + 1, len(pids)):
                if pids[j] in removed:
                    continue
                b = self.patterns[pids[j]]
                overlap = len(set(a.triggers).intersection(set(b.triggers)))
                if a.pattern_type == b.pattern_type and overlap >= 2:
                    total = a.usage_count + b.usage_count
                    a.success_rate = (a.success_rate * a.usage_count + b.success_rate * b.usage_count) / total
                    a.avg_cost = (a.avg_cost * a.usage_count + b.avg_cost * b.usage_count) / total
                    a.avg_time = (a.avg_time * a.usage_count + b.avg_time * b.usage_count) / total
                    a.usage_count = total
                    a.examples = (a.examples + b.examples)[:10]
                    a.triggers = list(dict.fromkeys(a.triggers + b.triggers))[:10]
                    a.confidence = self._confidence(a.usage_count, a.success_rate)
                    removed.add(pids[j])
        for rid in removed:
            self.patterns.pop(rid, None)

    def match_pattern(self, query: str) -> Optional[LearnedPattern]:
        if not self.patterns:
            return None
        query_tokens = set(self._extract_triggers(query))
        best = None
        best_score = -1.0
        for p in self.patterns.values():
            overlap = len(query_tokens.intersection(set(p.triggers)))
            score = overlap * 0.5 + p.confidence * 0.5
            if score > best_score:
                best = p
                best_score = score
        return best

    def update_pattern(self, pattern_id: str, success: bool, cost: float, time_spent: float) -> None:
        p = self.patterns.get(pattern_id)
        if p is None:
            return
        success_val = 1.0 if success else 0.0
        p.success_rate = self.ema_alpha * success_val + (1 - self.ema_alpha) * p.success_rate
        p.avg_cost = self.ema_alpha * float(cost) + (1 - self.ema_alpha) * p.avg_cost
        p.avg_time = self.ema_alpha * float(time_spent) + (1 - self.ema_alpha) * p.avg_time
        p.usage_count += 1
        p.confidence = self._confidence(p.usage_count, p.success_rate)

    def get_pattern_stats(self) -> Dict[str, Any]:
        return {
            "pattern_count": len(self.patterns),
            "patterns": [asdict(p) for p in self.patterns.values()],
        }

    def learn_from_episode(self, query: str, reasoning_trace: List[Dict[str, Any]], success: bool = True, cost: float = 1.0, time_spent: float = 0.0) -> None:
        """Incrementally learn patterns from individual episodes without waiting for batch analysis.
        
        This allows immediate pattern discovery even with limited episodes.
        """
        if not reasoning_trace:
            return
            
        tool_seq = tuple(self._extract_tool_sequence(reasoning_trace))
        if not tool_seq:
            return
            
        pattern_type = self._extract_pattern_type(query)
        triggers = self._extract_triggers(query)
        
        # Look for existing pattern with similar type and triggers
        best_match = None
        best_match_score = 0.0
        
        for pid, p in list(self.patterns.items()):
            if p.pattern_type != pattern_type:
                continue
            overlap = len(set(triggers).intersection(set(p.triggers)))
            score = overlap / (len(p.triggers) + 0.1)  # Jaccard-like similarity
            if score > best_match_score:
                best_match = (pid, p)
                best_match_score = score
        
        if best_match is not None and best_match_score >= 0.3:
            # Update existing pattern
            pid, p = best_match
            self.update_pattern(pid, success, cost, time_spent)
        else:
            # Create new pattern
            pid = str(uuid.uuid4())
            self.patterns[pid] = LearnedPattern(
                pattern_id=pid,
                pattern_type=pattern_type,
                triggers=triggers,
                tool_sequence=list(tool_seq),
                success_rate=1.0 if success else 0.0,
                avg_cost=float(cost),
                avg_time=float(time_spent),
                usage_count=1,
                examples=[query],
                confidence=self._confidence(1, 1.0 if success else 0.0),
            )

    def save_patterns(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as handle:
            json.dump([asdict(p) for p in self.patterns.values()], handle, indent=2)

    def load_patterns(self, filepath: str) -> None:
        if not os.path.exists(filepath):
            return
        with open(filepath, "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        self.patterns = {row["pattern_id"]: LearnedPattern(**row) for row in rows}

    def visualize_patterns(self) -> List[Dict[str, Any]]:
        return [
            {
                "pattern_id": p.pattern_id,
                "pattern_type": p.pattern_type,
                "usage_count": p.usage_count,
                "success_rate": round(p.success_rate, 3),
                "confidence": round(p.confidence, 3),
                "tool_sequence": " -> ".join(p.tool_sequence),
            }
            for p in self.patterns.values()
        ]


# Unit-test style examples (lightweight and import-safe):
# learner = PatternLearner(min_support=2)
# learner.analyze_traces([
#     {"query": "How many cars appear?", "reasoning_trace": [{"tool_used": "global_browse_tool"}], "success": True, "cost": 0.2, "time": 2.0},
#     {"query": "Count cars in scene", "reasoning_trace": [{"tool_used": "global_browse_tool"}], "success": True, "cost": 0.18, "time": 1.7},
# ])
