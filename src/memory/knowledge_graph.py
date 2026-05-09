from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover
    GraphDatabase = None  # type: ignore


LOGGER = logging.getLogger(__name__)


ENTITY_RE = {
    "character": re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"),
    "location": re.compile(r"\b(in|at|inside|outside)\s+([A-Za-z\s]{3,30})\b", re.IGNORECASE),
    "object": re.compile(r"\b(car|phone|table|chair|door|book|screen|camera|microphone)\b", re.IGNORECASE),
    "event": re.compile(r"\b(runs|walks|speaks|opens|closes|enters|leaves|sits|stands)\b", re.IGNORECASE),
}


@dataclass
class ExtractedFacts:
    characters: List[str]
    objects: List[str]
    locations: List[str]
    events: List[str]
    confidence: float


class VideoKnowledgeGraph:
    """Knowledge graph over entities/events in one video.

    Uses Neo4j if configured and available. Always maintains a local graph mirror
    to support development and testing without external services.
    """

    def __init__(self, video_id: str, neo4j_config: Dict[str, str], confidence_threshold: float = 0.8) -> None:
        self.video_id = video_id
        self.confidence_threshold = confidence_threshold
        self._driver = None
        self._lock = threading.RLock()

        self.nodes: Dict[str, Dict[str, Dict[str, Any]]] = {
            "Character": {},
            "Object": {},
            "Location": {},
            "Event": {},
        }
        self.edges: List[Dict[str, Any]] = []
        self._timestamps: List[Tuple[float, float]] = []

        self._connect_neo4j(neo4j_config)

    def _connect_neo4j(self, cfg: Dict[str, str]) -> None:
        if GraphDatabase is None:
            LOGGER.warning("neo4j driver unavailable; using in-memory graph fallback")
            return
        uri = cfg.get("uri")
        user = cfg.get("user")
        password = cfg.get("password")
        if not (uri and user and password):
            LOGGER.info("Neo4j not configured; using in-memory graph fallback")
            return
        try:
            self._driver = GraphDatabase.driver(uri, auth=(user, password), max_connection_lifetime=180)
        except Exception as exc:
            LOGGER.warning("Failed to connect Neo4j: %s", exc)
            self._driver = None

    def _extract_entities(self, text: str) -> ExtractedFacts:
        chars = sorted(set(ENTITY_RE["character"].findall(text)))
        locs = sorted(set([m[1].strip().title() for m in ENTITY_RE["location"].findall(text)]))
        objs = sorted(set([m.lower() for m in ENTITY_RE["object"].findall(text)]))
        events = sorted(set([m.lower() for m in ENTITY_RE["event"].findall(text)]))

        # Simple confidence proxy from extraction richness.
        score = min(1.0, 0.2 * len(chars) + 0.2 * len(locs) + 0.2 * len(objs) + 0.2 * len(events))
        return ExtractedFacts(chars, objs, locs, events, score)

    def _merge_node(self, label: str, key: str, props: Dict[str, Any]) -> None:
        key_norm = key.strip().lower()
        existing = self.nodes[label].get(key_norm, {})
        existing.update(props)
        self.nodes[label][key_norm] = existing

    def _add_edge(self, src: str, rel: str, dst: str, props: Optional[Dict[str, Any]] = None) -> None:
        self.edges.append({"src": src, "rel": rel, "dst": dst, "props": props or {}})

    def _write_neo4j(self, facts: ExtractedFacts, time_range: Optional[Tuple[float, float]]) -> None:
        if self._driver is None:
            return

        def _tx(tx):
            for c in facts.characters:
                tx.run(
                    "MERGE (n:Character {video_id:$video_id, name:$name}) "
                    "SET n.last_seen = datetime()",
                    video_id=self.video_id,
                    name=c,
                )
            for o in facts.objects:
                tx.run(
                    "MERGE (n:Object {video_id:$video_id, name:$name}) "
                    "SET n.last_seen = datetime()",
                    video_id=self.video_id,
                    name=o,
                )
            for l in facts.locations:
                tx.run(
                    "MERGE (n:Location {video_id:$video_id, name:$name})",
                    video_id=self.video_id,
                    name=l,
                )
            for e in facts.events:
                tx.run(
                    "MERGE (n:Event {video_id:$video_id, description:$desc})",
                    video_id=self.video_id,
                    desc=e,
                )

        with self._driver.session() as session:
            session.execute_write(_tx)

    def update_from_reasoning(self, reasoning_trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            updates = 0
            for step in reasoning_trace:
                observation = str(step.get("observation", ""))
                tool_params = step.get("tool_params", {}) or {}
                facts = self._extract_entities(observation)
                if facts.confidence < self.confidence_threshold:
                    continue

                time_range = tool_params.get("time_range") or tool_params.get("time_ranges_hhmmss")
                if isinstance(time_range, (list, tuple)) and len(time_range) == 2:
                    try:
                        start = float(time_range[0])
                        end = float(time_range[1])
                        self._timestamps.append((start, end))
                    except Exception:
                        pass

                for c in facts.characters:
                    self._merge_node("Character", c, {"name": c})
                for o in facts.objects:
                    self._merge_node("Object", o, {"name": o})
                for l in facts.locations:
                    self._merge_node("Location", l, {"name": l})
                for e in facts.events:
                    self._merge_node("Event", e, {"description": e})

                for c in facts.characters:
                    for l in facts.locations:
                        self._add_edge(f"Character:{c}", "APPEARS_IN", f"Location:{l}")
                    for e in facts.events:
                        self._add_edge(f"Character:{c}", "PERFORMS", f"Event:{e}")
                for o in facts.objects:
                    for l in facts.locations:
                        self._add_edge(f"Object:{o}", "LOCATED_AT", f"Location:{l}")

                self._write_neo4j(facts, None)
                updates += 1

            return {"updated_steps": updates, "node_count": sum(len(v) for v in self.nodes.values())}

    def query_entity(self, entity_name: str) -> Dict[str, Any]:
        key = entity_name.strip().lower()
        out = {}
        for label, label_nodes in self.nodes.items():
            if key in label_nodes:
                out[label] = label_nodes[key]
        return out

    def query_temporal(self, start_time: float, end_time: float) -> Dict[str, Any]:
        matched = [r for r in self._timestamps if r[0] <= end_time and r[1] >= start_time]
        return {
            "ranges": matched,
            "count": len(matched),
            "entities": self.get_statistics().get("node_count", 0),
        }

    def query_relationship(self, entity1: str, entity2: str) -> List[Dict[str, Any]]:
        e1 = entity1.lower()
        e2 = entity2.lower()
        return [
            edge
            for edge in self.edges
            if e1 in edge["src"].lower() and e2 in edge["dst"].lower()
            or e2 in edge["src"].lower() and e1 in edge["dst"].lower()
        ]

    def get_coverage(self) -> float:
        if not self._timestamps:
            return 0.0
        merged = sorted(self._timestamps, key=lambda x: x[0])
        covered = 0.0
        cur_s, cur_e = merged[0]
        for s, e in merged[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                covered += max(0.0, cur_e - cur_s)
                cur_s, cur_e = s, e
        covered += max(0.0, cur_e - cur_s)
        total_span = max((e for _, e in merged), default=0.0)
        return covered / total_span if total_span > 0 else 0.0

    def export_graph(self) -> Dict[str, Any]:
        nodes = []
        for label, entries in self.nodes.items():
            for key, props in entries.items():
                nodes.append({"id": f"{label}:{key}", "label": label, "properties": props})
        links = [
            {
                "source": e["src"],
                "target": e["dst"],
                "type": e["rel"],
                "properties": e["props"],
            }
            for e in self.edges
        ]
        return {"nodes": nodes, "links": links}

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "node_count": sum(len(v) for v in self.nodes.values()),
            "edge_count": len(self.edges),
            "by_type": {k: len(v) for k, v in self.nodes.items()},
            "coverage": self.get_coverage(),
        }

    def rollback_last_update(self) -> None:
        if self.edges:
            self.edges.pop()

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
