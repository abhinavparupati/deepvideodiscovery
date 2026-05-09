from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _token_f1(pred: str, gold: str) -> float:
    p_tokens = _normalize_text(pred).split()
    g_tokens = _normalize_text(gold).split()
    if not p_tokens or not g_tokens:
        return 0.0
    p_counter = Counter(p_tokens)
    g_counter = Counter(g_tokens)
    common = sum((p_counter & g_counter).values())
    if common == 0:
        return 0.0
    precision = common / len(p_tokens)
    recall = common / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def _extract_answer_from_json_obj(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for key in ["answer", "answer_text", "content", "description", "value"]:
            if key in obj:
                return _extract_answer_from_json_obj(obj[key])
        for value in obj.values():
            out = _extract_answer_from_json_obj(value)
            if out:
                return out
    if isinstance(obj, list):
        for item in obj:
            out = _extract_answer_from_json_obj(item)
            if out:
                return out
    return ""


def _extract_clean_answer(raw_answer: str) -> str:
    if not raw_answer:
        return ""

    text = str(raw_answer).strip()

    # Try direct JSON parse.
    try:
        parsed = json.loads(text)
        extracted = _extract_answer_from_json_obj(parsed)
        if extracted:
            return str(extracted).strip()
    except Exception:
        pass

    # Try fenced JSON blocks.
    block_matches = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in block_matches:
        block = block.strip()
        try:
            parsed = json.loads(block)
            extracted = _extract_answer_from_json_obj(parsed)
            if extracted:
                return str(extracted).strip()
        except Exception:
            pass

    # Try common answer key patterns in plain text.
    patterns = [
        r'"answer"\s*:\s*"([^\"]+)"',
        r'"description"\s*:\s*"([^\"]+)"',
        r'Final answer\s*:\s*(.*)$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()

    return text


def _exact_match(pred: str, gold: str) -> float:
    return 1.0 if _normalize_text(pred) == _normalize_text(gold) and pred and gold else 0.0


def _contains_match(pred: str, gold: str) -> float:
    p = _normalize_text(pred)
    g = _normalize_text(gold)
    if not p or not g:
        return 0.0
    return 1.0 if (g in p or p in g) else 0.0


def _score_rows(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    scored: List[Dict[str, Any]] = []
    for row in rows:
        raw_pred = str(row.get("answer", "") or "")
        gold = str(row.get("ground_truth", "") or "")
        clean_pred = _extract_clean_answer(raw_pred)
        scored.append(
            {
                "query_id": row.get("query_id", ""),
                "query_type": row.get("query_type", "novel"),
                "source": row.get("source", "reasoning"),
                "gold": gold,
                "raw_pred": raw_pred,
                "clean_pred": clean_pred,
                "exact_match": _exact_match(clean_pred, gold),
                "contains_match": _contains_match(clean_pred, gold),
                "token_f1": _token_f1(clean_pred, gold),
            }
        )
    return pd.DataFrame(scored)


def _aggregate_scores(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty:
        return {"exact_match": 0.0, "contains_match": 0.0, "token_f1": 0.0}
    return {
        "exact_match": float(df["exact_match"].mean()),
        "contains_match": float(df["contains_match"].mean()),
        "token_f1": float(df["token_f1"].mean()),
    }


def _plot_accuracy(summary_df: pd.DataFrame, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    systems = summary_df["system"].tolist()
    x = range(len(systems))

    width = 0.25
    ax.bar([i - width for i in x], summary_df["exact_match"], width=width, label="exact_match")
    ax.bar(x, summary_df["contains_match"], width=width, label="contains_match")
    ax.bar([i + width for i in x], summary_df["token_f1"], width=width, label="token_f1")

    ax.set_xticks(list(x))
    ax.set_xticklabels(systems)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Accuracy-Only Metrics")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run accuracy-only analysis on evaluation raw_data.json")
    parser.add_argument("--input", required=True, help="Path to results raw_data.json")
    parser.add_argument("--output", required=True, help="Output folder for accuracy-only artifacts")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as handle:
        report = json.load(handle)

    raw = report.get("raw", {})
    original_rows = raw.get("original", [])
    memory_rows = raw.get("memory", [])

    original_df = _score_rows(original_rows)
    memory_df = _score_rows(memory_rows)

    os.makedirs(args.output, exist_ok=True)

    original_df.to_csv(os.path.join(args.output, "original_scored_rows.csv"), index=False)
    memory_df.to_csv(os.path.join(args.output, "memory_scored_rows.csv"), index=False)

    summary = pd.DataFrame(
        [
            {"system": "original", **_aggregate_scores(original_df)},
            {"system": "memory", **_aggregate_scores(memory_df)},
        ]
    )
    summary.to_csv(os.path.join(args.output, "accuracy_summary.csv"), index=False)

    by_type_rows = []
    for system_name, df in [("original", original_df), ("memory", memory_df)]:
        for qtype in sorted(df["query_type"].dropna().unique().tolist()):
            sub = df[df["query_type"] == qtype]
            by_type_rows.append({"system": system_name, "query_type": qtype, **_aggregate_scores(sub)})
    by_type_df = pd.DataFrame(by_type_rows)
    by_type_df.to_csv(os.path.join(args.output, "accuracy_by_query_type.csv"), index=False)

    _plot_accuracy(summary, os.path.join(args.output, "accuracy_metrics.png"))

    print("Accuracy-only analysis complete.")
    print(f"Artifacts written to: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
