from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

from dvd.build_database import clip_search_tool, frame_inspect_tool, global_browse_tool


CHARACTER_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b")
OBJECT_RE = re.compile(r"\b(car|phone|table|chair|door|book|screen|camera|microphone)\b", re.IGNORECASE)
LOCATION_RE = re.compile(r"\b(in|at|inside|outside)\s+([A-Za-z\s]{3,30})\b", re.IGNORECASE)
ACTION_RE = re.compile(r"\b(run|walk|speak|open|close|enter|leave|sit|stand|hold|look)\w*\b", re.IGNORECASE)
TIME_RE = re.compile(r"\b(?:\d{2}:)?\d{2}:\d{2}\b")


def extract_characters(text: str) -> List[str]:
    return sorted(set(CHARACTER_RE.findall(text)))


def extract_objects(text: str) -> List[str]:
    return sorted(set([x.lower() for x in OBJECT_RE.findall(text)]))


def extract_locations(text: str) -> List[str]:
    return sorted(set([m[1].strip().title() for m in LOCATION_RE.findall(text)]))


def extract_actions(text: str) -> List[str]:
    return sorted(set([x.lower() for x in ACTION_RE.findall(text)]))


def extract_temporal_expressions(text: str) -> List[str]:
    return sorted(set(TIME_RE.findall(text)))


def calculate_confidence(text: str) -> float:
    richness = (
        len(extract_characters(text))
        + len(extract_objects(text))
        + len(extract_locations(text))
        + len(extract_actions(text))
    )
    return min(1.0, 0.15 * richness)


def _enhance_result(result: str, time_range: Any = None) -> Dict[str, Any]:
    entities = {
        "characters": extract_characters(result),
        "objects": extract_objects(result),
        "locations": extract_locations(result),
    }
    relationships = []
    for c in entities["characters"]:
        for l in entities["locations"]:
            relationships.append({"type": "APPEARS_IN", "from": c, "to": l})
    temporal_info = {
        "mentions": extract_temporal_expressions(result),
        "input_time_range": time_range,
    }
    return {
        "original": result,
        "entities": entities,
        "relationships": relationships,
        "temporal_info": temporal_info,
        "actions": extract_actions(result),
        "confidence": calculate_confidence(result),
    }


class MemoryEnhancedFrameInspect:
    def __call__(self, time_range, query, database, enhance: bool = True):
        result = frame_inspect_tool(database=database, question=query, time_ranges_hhmmss=time_range)
        if not enhance:
            return result
        return _enhance_result(result, time_range)


class MemoryEnhancedClipSearch:
    def __call__(self, event_description, database, top_k: int = 16, enhance: bool = True):
        result = clip_search_tool(database=database, event_description=event_description, top_k=top_k)
        if not enhance:
            return result
        return _enhance_result(result)


class MemoryEnhancedGlobalBrowse:
    def __call__(self, query, database, enhance: bool = True):
        result = global_browse_tool(database=database, query=query)
        if not enhance:
            return result
        return _enhance_result(result)
