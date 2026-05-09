from __future__ import annotations

from typing import Any, Dict, List


def calculate_accuracy(rows: List[Dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    correct = 0
    for row in rows:
        pred = str(row.get("answer", "")).strip().lower()
        gold = str(row.get("ground_truth", "")).strip().lower()
        if pred and gold and pred == gold:
            correct += 1
    return correct / len(rows)


def calculate_cost(rows: List[Dict[str, Any]]) -> float:
    return float(sum(float(r.get("cost", 0.0)) for r in rows))


def calculate_time(rows: List[Dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return float(sum(float(r.get("latency", 0.0)) for r in rows) / len(rows))


def cache_hit_rate(rows: List[Dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    hits = sum(1 for r in rows if r.get("source") == "cache")
    return hits / len(rows)


def pattern_usage_rate(rows: List[Dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    uses = sum(1 for r in rows if r.get("source") == "pattern")
    return uses / len(rows)


def knowledge_graph_coverage(stats: Dict[str, Any]) -> float:
    return float(stats.get("coverage", 0.0))


def cost_savings_over_time(original_rows: List[Dict[str, Any]], memory_rows: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    n = min(len(original_rows), len(memory_rows))
    out = []
    cumulative = 0.0
    for i in range(n):
        cumulative += float(original_rows[i].get("cost", 0.0)) - float(memory_rows[i].get("cost", 0.0))
        out.append({"query_index": i + 1, "cumulative_savings": cumulative})
    return out
