from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List


@dataclass
class QueryMetric:
    timestamp: str
    query_type: str
    memory_source: str
    cost: float
    latency: float
    baseline_cost: float
    baseline_latency: float


class QueryMetricsTracker:
    def __init__(self, output_path: str) -> None:
        self.output_path = output_path
        self.records: List[QueryMetric] = []
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    def log(
        self,
        query_type: str,
        memory_source: str,
        cost: float,
        latency: float,
        baseline_cost: float,
        baseline_latency: float,
    ) -> None:
        record = QueryMetric(
            timestamp=datetime.now(timezone.utc).isoformat(),
            query_type=query_type,
            memory_source=memory_source,
            cost=float(cost),
            latency=float(latency),
            baseline_cost=float(baseline_cost),
            baseline_latency=float(baseline_latency),
        )
        self.records.append(record)
        with open(self.output_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record)) + "\n")

    def summary(self) -> Dict[str, float]:
        if not self.records:
            return {
                "queries": 0,
                "avg_cost": 0.0,
                "avg_latency": 0.0,
                "cost_savings": 0.0,
                "latency_savings": 0.0,
            }
        n = len(self.records)
        total_cost = sum(r.cost for r in self.records)
        total_latency = sum(r.latency for r in self.records)
        baseline_cost = sum(r.baseline_cost for r in self.records)
        baseline_latency = sum(r.baseline_latency for r in self.records)
        return {
            "queries": n,
            "avg_cost": total_cost / n,
            "avg_latency": total_latency / n,
            "cost_savings": baseline_cost - total_cost,
            "latency_savings": baseline_latency - total_latency,
        }
