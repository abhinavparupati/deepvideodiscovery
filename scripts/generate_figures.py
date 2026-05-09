from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def ensure(path: str):
    os.makedirs(path, exist_ok=True)


def architecture_diagram(out_path: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    boxes = [
        (0.05, 0.6, "Video Input"),
        (0.25, 0.6, "Caption + Vector DB"),
        (0.5, 0.6, "DVD Reasoning Agent"),
        (0.75, 0.6, "Answer Output"),
        (0.5, 0.25, "Memory Layer\n(Episodic + Pattern + KG)"),
    ]
    for x, y, t in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.2, 0.2, fill=False, linewidth=2))
        ax.text(x + 0.1, y + 0.1, t, ha="center", va="center")
    ax.annotate("", xy=(0.25, 0.7), xytext=(0.25, 0.7), arrowprops=dict(arrowstyle="->"))
    ax.plot([0.25, 0.5], [0.7, 0.7], color="black")
    ax.plot([0.5, 0.75], [0.7, 0.7], color="black")
    ax.plot([0.6, 0.6], [0.6, 0.45], color="black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    fig.savefig(out_path.replace(".png", ".pdf"))
    fig.savefig(out_path.replace(".png", ".svg"))
    plt.close(fig)


def performance_table(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(8, 2 + len(df) * 0.4))
    ax.axis("off")
    table = ax.table(cellText=df.values, colLabels=df.columns, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    fig.savefig(out_path.replace(".png", ".pdf"))
    fig.savefig(out_path.replace(".png", ".svg"))
    plt.close(fig)


def learning_curve(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df.iloc[:, 0], df.iloc[:, 1], marker="o", color="#0072B2")
    ax.set_title("Learning Curve")
    ax.set_xlabel(df.columns[0])
    ax.set_ylabel(df.columns[1])
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    fig.savefig(out_path.replace(".png", ".pdf"))
    fig.savefig(out_path.replace(".png", ".svg"))
    plt.close(fig)


def memory_stats(json_path: str, out_path: str):
    stats = json.load(open(json_path, "r", encoding="utf-8"))
    labels = list(stats.keys())
    vals = [stats[k] for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, vals, color=["#009E73", "#E69F00", "#56B4E9"][: len(labels)])
    ax.set_title("Memory Statistics")
    ax.set_ylim(0, max(1.0, max(vals) * 1.2 if vals else 1.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    fig.savefig(out_path.replace(".png", ".pdf"))
    fig.savefig(out_path.replace(".png", ".svg"))
    plt.close(fig)


def query_type_breakdown(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(8, 4))
    for col in df.columns[1:]:
        ax.plot(df[df.columns[0]], df[col], marker="o", label=col)
    ax.legend()
    ax.set_title("Query Type Analysis")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    fig.savefig(out_path.replace(".png", ".pdf"))
    fig.savefig(out_path.replace(".png", ".svg"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    ensure("diagrams")
    ensure("tables")
    ensure("plots")

    architecture_diagram("diagrams/architecture.png")
    performance_table(f"{args.results}/comparison_table.csv", "tables/performance_comparison.png")

    cost_curve_csv = f"{args.results}/cost_over_time.csv"
    if os.path.exists(cost_curve_csv):
        learning_curve(cost_curve_csv, "plots/learning_curve.png")

    mem_json = f"{args.results}/memory_stats.json"
    if os.path.exists(mem_json):
        memory_stats(mem_json, "plots/memory_breakdown.png")

    type_csv = f"{args.results}/by_query_type.csv"
    if os.path.exists(type_csv):
        query_type_breakdown(type_csv, "plots/query_type_analysis.png")


if __name__ == "__main__":
    main()
