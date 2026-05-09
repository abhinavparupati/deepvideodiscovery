from __future__ import annotations

import json
import os
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_cost_comparison(results: Dict[str, Any], output_dir: str) -> str:
    _ensure_dir(output_dir)
    vals = [results["cost"]["original"], results["cost"]["memory"]]
    labels = ["Original", "Memory"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, vals, color=["#8c8c8c", "#1f77b4"])
    ax.set_title("Total Cost Comparison")
    ax.set_ylabel("Cost (normalized)")
    out = os.path.join(output_dir, "cost_comparison.png")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_learning_curve(results: Dict[str, Any], output_dir: str) -> str:
    _ensure_dir(output_dir)
    curve = pd.DataFrame(results["memory_stats"]["cost_savings_curve"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve["query_index"], curve["cumulative_savings"], color="#2ca02c")
    ax.set_title("Cumulative Cost Savings")
    ax.set_xlabel("Query #")
    ax.set_ylabel("Savings")
    out = os.path.join(output_dir, "learning_curve.png")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_accuracy_comparison(results: Dict[str, Any], output_dir: str) -> str:
    _ensure_dir(output_dir)
    rows = []
    for qtype, stat in results["by_query_type"].items():
        rows.append({"query_type": qtype, "system": "Original", "accuracy": stat["original_accuracy"]})
        rows.append({"query_type": qtype, "system": "Memory", "accuracy": stat["memory_accuracy"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for sys_name, color in [("Original", "#8c8c8c"), ("Memory", "#1f77b4")]:
        sub = df[df["system"] == sys_name]
        ax.plot(sub["query_type"], sub["accuracy"], marker="o", label=sys_name, color=color)
    ax.legend()
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy by Query Type")
    out = os.path.join(output_dir, "accuracy_comparison.png")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_memory_stats(results: Dict[str, Any], output_dir: str) -> str:
    _ensure_dir(output_dir)
    stats = {
        "cache_hit_rate": results["memory_stats"].get("cache_hit_rate", 0.0),
        "pattern_usage_rate": results["memory_stats"].get("pattern_usage_rate", 0.0),
    }
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(stats.keys()), list(stats.values()), color=["#17becf", "#ff7f0e"])
    ax.set_ylim(0, 1)
    ax.set_title("Memory Utilization")
    out = os.path.join(output_dir, "memory_stats.png")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_html_report(results: Dict[str, Any], output_html: str) -> str:
    os.makedirs(os.path.dirname(output_html), exist_ok=True)
    summary_df = pd.DataFrame(
        [
            {"metric": "accuracy", "original": results["accuracy"]["original"], "memory": results["accuracy"]["memory"]},
            {"metric": "cost", "original": results["cost"]["original"], "memory": results["cost"]["memory"]},
            {"metric": "time", "original": results["time"]["original"], "memory": results["time"]["memory"]},
        ]
    )
    fig = px.bar(summary_df, x="metric", y=["original", "memory"], barmode="group", title="System Summary")

    html = "<html><head><title>DVD Evaluation Report</title></head><body>"
    html += "<h1>Memory-Augmented DVD Evaluation</h1>"
    html += fig.to_html(full_html=False, include_plotlyjs="cdn")
    html += "<h2>Raw JSON</h2><pre>" + json.dumps(results, indent=2) + "</pre>"
    html += "</body></html>"

    with open(output_html, "w", encoding="utf-8") as handle:
        handle.write(html)
    return output_html
