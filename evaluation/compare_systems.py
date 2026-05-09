from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from dvd.dvd_core import DVDCoreAgent
from dvd.utils import extract_answer
from evaluation.metrics import (
    cache_hit_rate,
    calculate_accuracy,
    calculate_cost,
    calculate_time,
    cost_savings_over_time,
    pattern_usage_rate,
)
from src.agent.memory_augmented_agent import MemoryAugmentedDVD


@dataclass
class EvalRow:
    query_id: str
    query: str
    ground_truth: str
    answer: str
    source: str
    cost: float
    latency: float
    query_type: str


class SystemEvaluator:
    """Compare Original DVD vs Memory-Augmented DVD."""

    def __init__(
        self,
        test_queries_path: str,
        ground_truth_path: str,
        video_db_path: str,
        caption_path: str,
        max_iterations: int = 6,
        verbose: bool = True,
    ):
        self.original_dvd = DVDCoreAgent(video_db_path, caption_path, max_iterations)
        self.memory_dvd = MemoryAugmentedDVD(video_db_path, caption_path, max_iterations)
        self.queries = self._load_jsonl_or_json(test_queries_path)
        self.ground_truth = self._load_ground_truth(ground_truth_path)
        self.verbose = verbose

    def _load_jsonl_or_json(self, path: str) -> List[Dict[str, Any]]:
        p = Path(path)
        if p.suffix == ".jsonl":
            rows = []
            with p.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            return rows
        with p.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return data
        return data.get("queries", [])

    def _load_ground_truth(self, path: str) -> Dict[str, str]:
        data = self._load_jsonl_or_json(path)
        out = {}
        for row in data:
            qid = str(row.get("id", row.get("query_id", "")))
            out[qid] = str(row.get("answer", row.get("ground_truth", "")))
        return out

    def prepare_queries(
        self,
        scenario: str,
        target_count: int | None = None,
        fast_profile: bool = False,
    ) -> List[Dict[str, Any]]:
        base = list(self.queries)
        if scenario == "cold_start":
            out = base
            if target_count is not None and len(out) > target_count:
                out = out[:target_count]
            return out

        # For realistic runs with target_count, keep a balanced workload so that
        # fast-mode comparisons complete in practical time.
        if scenario == "realistic" and target_count is not None:
            total = max(1, target_count)
            if fast_profile:
                # Aggressive profile for local-model constraints.
                # Keep expensive novel calls low and fill the remainder with
                # exact/similar variants for quick comparative runs.
                novel_budget = max(1, int(total * 0.15))
                exact_budget = max(1, int(total * 0.35))
            else:
                novel_budget = max(1, int(total * 0.5))
                exact_budget = max(1, int(total * 0.2))
            similar_budget = total - novel_budget - exact_budget
            if similar_budget < 0:
                similar_budget = 0

            seed = base[: min(len(base), novel_budget)]
            out = [dict(row, query_type="novel") for row in seed]

            idx = 0
            while len(out) < novel_budget + exact_budget and seed:
                row = seed[idx % len(seed)]
                out.append(dict(row, query_type="exact"))
                idx += 1

            idx = 0
            while len(out) < total and seed:
                row = dict(seed[idx % len(seed)])
                row["query"] = f"In other words: {row['query']}"
                row["query_type"] = "similar"
                out.append(row)
                idx += 1

            return out[:total]

        out = [dict(row, query_type="novel") for row in base]

        if scenario in ("repeated", "realistic"):
            repeats = []
            if scenario == "repeated":
                repeat_budget = max(0, (target_count or len(base)) - len(out))
                while repeat_budget > 0:
                    for row in base:
                        if repeat_budget <= 0:
                            break
                        repeats.append(dict(row, query_type="exact"))
                        repeat_budget -= 1
            else:
                for i, row in enumerate(base):
                    if i % 5 == 0:
                        repeats.append(dict(row, query_type="exact"))
            out.extend(repeats)

        if scenario == "realistic":
            for i, row in enumerate(base):
                if i % 2 == 0:
                    paraphrase = dict(row)
                    paraphrase["query"] = f"In other words: {row['query']}"
                    paraphrase["query_type"] = "similar"
                    out.append(paraphrase)

        # Always enforce upper bound if requested.
        # NOTE: previous behavior only capped repeated scenario, which made
        # realistic runs unexpectedly much larger than --num_queries.
        if target_count is not None and len(out) > target_count:
            out = out[:target_count]

        return out

    def run_original(self, row: Dict[str, Any]) -> EvalRow:
        t0 = time.perf_counter()
        msgs = self.original_dvd.run(row["query"])
        latency = time.perf_counter() - t0
        # Extract answer from last message, ensuring None is converted to empty string
        answer = ""
        if msgs:
            extracted = extract_answer(msgs[-1])
            answer = extracted if extracted is not None else ""
        return EvalRow(
            query_id=str(row.get("id", row.get("query_id", ""))),
            query=row["query"],
            ground_truth=self.ground_truth.get(str(row.get("id", row.get("query_id", ""))), ""),
            answer=answer or "",
            source="reasoning",
            cost=1.0,
            latency=latency,
            query_type=row.get("query_type", "novel"),
        )

    def run_memory(self, row: Dict[str, Any], video_id: str = "unknown") -> EvalRow:
        result = self.memory_dvd.answer_query(row["query"], video_id=video_id)
        # Safely extract answer, handling None and converting to string
        answer_val = result.get("answer") if result else None
        answer_str = str(answer_val) if answer_val is not None else ""
        return EvalRow(
            query_id=str(row.get("id", row.get("query_id", ""))),
            query=row["query"],
            ground_truth=self.ground_truth.get(str(row.get("id", row.get("query_id", ""))), ""),
            answer=answer_str or "",
            source=result.get("source", "reasoning") if result else "reasoning",
            cost=0.01 if (result and result.get("source") == "cache") else (0.5 if (result and result.get("source") == "pattern") else 1.0),
            latency=float(result.get("latency", 0.0)) if result else 0.0,
            query_type=row.get("query_type", "novel"),
        )

    def run_evaluation(
        self,
        scenario: str = "realistic",
        video_id: str = "unknown",
        target_count: int | None = None,
        skip_original: bool = False,
        reuse_exact_queries: bool = False,
        fast_profile: bool = False,
    ) -> Dict[str, Any]:
        results = {"original": [], "memory": []}
        eval_count = 0
        t_all = time.perf_counter()
        original_cache: Dict[str, EvalRow] = {}
        memory_cache: Dict[str, EvalRow] = {}
        original_qid_cache: Dict[str, EvalRow] = {}
        memory_qid_cache: Dict[str, EvalRow] = {}
        for row in self.prepare_queries(scenario, target_count=target_count, fast_profile=fast_profile):
            eval_count += 1
            cache_key = str(row.get("query", "")).strip().lower()
            qid_key = str(row.get("id", row.get("query_id", ""))).strip()
            if skip_original:
                o = EvalRow(
                    query_id=str(row.get("id", row.get("query_id", ""))),
                    query=row.get("query", ""),
                    ground_truth=self.ground_truth.get(str(row.get("id", row.get("query_id", ""))), ""),
                    answer="",
                    source="skipped",
                    cost=0.0,
                    latency=0.0,
                    query_type=row.get("query_type", "novel"),
                )
            else:
                can_reuse_by_qid = reuse_exact_queries and row.get("query_type") in ("exact", "similar") and qid_key in original_qid_cache
                if can_reuse_by_qid:
                    prev = original_qid_cache[qid_key]
                    o = EvalRow(**asdict(prev))
                    o.query_id = qid_key
                    o.query_type = row.get("query_type", "novel")
                    o.source = "reused"
                elif reuse_exact_queries and cache_key in original_cache:
                    prev = original_cache[cache_key]
                    o = EvalRow(**asdict(prev))
                    o.query_id = str(row.get("id", row.get("query_id", "")))
                    o.query_type = row.get("query_type", "novel")
                    o.source = "reused"
                else:
                    try:
                        o = self.run_original(row)
                    except Exception as exc:
                        if self.verbose:
                            print(f"[EVAL {eval_count}] Original agent failed for query '{row['query'][:60]}': {exc}")
                        o = EvalRow(
                            query_id=str(row.get("id", row.get("query_id", ""))),
                            query=row.get("query", ""),
                            ground_truth=self.ground_truth.get(str(row.get("id", row.get("query_id", ""))), ""),
                            answer="",
                            source="reasoning",
                            cost=1.0,
                            latency=0.0,
                            query_type=row.get("query_type", "novel"),
                        )
                    if reuse_exact_queries:
                        original_cache[cache_key] = o
                        if qid_key:
                            original_qid_cache[qid_key] = o
            can_reuse_mem_by_qid = reuse_exact_queries and row.get("query_type") in ("exact", "similar") and qid_key in memory_qid_cache
            if can_reuse_mem_by_qid:
                prev = memory_qid_cache[qid_key]
                m = EvalRow(**asdict(prev))
                m.query_id = qid_key
                m.query_type = row.get("query_type", "novel")
                m.source = "reused"
            elif reuse_exact_queries and cache_key in memory_cache:
                prev = memory_cache[cache_key]
                m = EvalRow(**asdict(prev))
                m.query_id = str(row.get("id", row.get("query_id", "")))
                m.query_type = row.get("query_type", "novel")
                m.source = "reused"
            else:
                try:
                    m = self.run_memory(row, video_id=video_id)
                except Exception as exc:
                    if self.verbose:
                        print(f"[EVAL {eval_count}] Memory agent failed for query '{row['query'][:60]}': {exc}")
                    m = EvalRow(
                        query_id=str(row.get("id", row.get("query_id", ""))),
                        query=row.get("query", ""),
                        ground_truth=self.ground_truth.get(str(row.get("id", row.get("query_id", ""))), ""),
                        answer="",
                        source="reasoning",
                        cost=1.0,
                        latency=0.0,
                        query_type=row.get("query_type", "novel"),
                    )
                if reuse_exact_queries:
                    memory_cache[cache_key] = m
                    if qid_key:
                        memory_qid_cache[qid_key] = m
            
            if self.verbose:
                print(f"[EVAL {eval_count}] Q: {row['query'][:60]}... | Type: {row.get('query_type', 'unknown')}")
                print(f"        Original: source={o.source}, has_answer={'Yes' if o.answer else 'No'}, cost={o.cost:.2f}, latency={o.latency:.3f}s")
                print(f"        Memory:   source={m.source}, has_answer={'Yes' if m.answer else 'No'}, cost={m.cost:.2f}, latency={m.latency:.3f}s")
            elif eval_count % 10 == 0:
                elapsed = time.perf_counter() - t_all
                print(f"Progress: {eval_count} queries evaluated in {elapsed:.1f}s")
            
            results["original"].append(asdict(o))
            results["memory"].append(asdict(m))
        return self.generate_report(results)

    def generate_report(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        original = results["original"]
        memory = results["memory"]
        return {
            "accuracy": {
                "original": calculate_accuracy(original),
                "memory": calculate_accuracy(memory),
            },
            "cost": {
                "original": calculate_cost(original),
                "memory": calculate_cost(memory),
            },
            "time": {
                "original": calculate_time(original),
                "memory": calculate_time(memory),
            },
            "memory_stats": {
                "cache_hit_rate": cache_hit_rate(memory),
                "pattern_usage_rate": pattern_usage_rate(memory),
                "cost_savings_curve": cost_savings_over_time(original, memory),
            },
            "by_query_type": self.breakdown_by_type(results),
            "raw": results,
        }

    def breakdown_by_type(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for qtype in ["exact", "similar", "novel"]:
            o = [r for r in results["original"] if r.get("query_type") == qtype]
            m = [r for r in results["memory"] if r.get("query_type") == qtype]
            if not o and not m:
                continue
            out[qtype] = {
                "original_accuracy": calculate_accuracy(o),
                "memory_accuracy": calculate_accuracy(m),
                "original_cost": calculate_cost(o),
                "memory_cost": calculate_cost(m),
                "original_time": calculate_time(o),
                "memory_time": calculate_time(m),
            }
        return out
