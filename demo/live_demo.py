from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass

from rich.console import Console
from rich.panel import Panel
from rich.progress import track
from rich.table import Table


console = Console()


@dataclass
class DemoResult:
    answer: str
    source: str
    latency: float
    cost: float


def fake_query(query: str, mode: str) -> DemoResult:
    if mode == "first":
        time.sleep(1.0)
        return DemoResult("Red sports car", "Full reasoning (7 steps)", 2.3, 0.15)
    if mode == "repeat":
        time.sleep(0.1)
        return DemoResult("Red sports car", "Cache (0 steps)", 0.02, 0.001)
    if mode == "similar":
        time.sleep(0.4)
        return DemoResult("Likely the same red vehicle", "Pattern-guided reasoning", 0.67, 0.05)
    return DemoResult("Graph updated with new entities", "Knowledge graph update", 0.4, 0.01)


def show_welcome():
    panel = Panel(
        "Memory-Augmented Deep Video Discovery\\nLive Demo",
        title="DVD Demo",
        subtitle="Interactive Showcase",
        expand=False,
    )
    console.print(panel)


def demo_repeated_query(recording: bool = False):
    q = "What color is the protagonist's car?"
    console.print(f"\\n[bold]Demo 1[/bold] Repeated Query\\n-> {q}")

    r1 = fake_query(q, "first")
    console.print(f"First time:  time={r1.latency}s, cost=${r1.cost}, source={r1.source}, answer={r1.answer}")

    if not recording:
        input("Press Enter to ask again...")

    r2 = fake_query(q, "repeat")
    console.print(f"Second time: time={r2.latency}s, cost=${r2.cost}, source={r2.source}, answer={r2.answer}")
    console.print(f"Savings: ${r1.cost - r2.cost:.3f} ({(1 - r2.cost / r1.cost) * 100:.1f}%)")


def demo_similar_query():
    console.print("\\n[bold]Demo 2[/bold] Similar Query")
    r = fake_query("Is the car color the same as before?", "similar")
    console.print(f"Pattern match source: {r.source}")
    console.print(f"Time={r.latency}s Cost=${r.cost} Answer={r.answer}")


def demo_knowledge_graph():
    console.print("\\n[bold]Demo 3[/bold] Knowledge Graph Growth")
    for _ in track(range(10), description="Asking follow-up questions..."):
        _ = fake_query("Who is in the scene?", "kg")
        time.sleep(0.05)
    console.print("Graph coverage increased across 10 queries.")


def demo_dashboard():
    console.print("\\n[bold]Demo 4[/bold] Real-time Metrics")
    table = Table(title="Live Metrics")
    table.add_column("Metric")
    table.add_column("Value")

    queries = 15
    cache_hits = 3
    pattern_usage = 7
    total_savings = 1.23
    avg_time = 0.8

    table.add_row("Queries processed", str(queries))
    table.add_row("Cache hits", f"{cache_hits} ({cache_hits / queries * 100:.0f}%)")
    table.add_row("Pattern usage", f"{pattern_usage} ({pattern_usage / queries * 100:.0f}%)")
    table.add_row("Total savings", f"${total_savings:.2f} (67%)")
    table.add_row("Avg response time", f"{avg_time:.1f}s")
    console.print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", action="store_true", help="Skip interactive pauses")
    parser.add_argument("--real", action="store_true", help="Reserved flag for real backend mode")
    args = parser.parse_args()

    show_welcome()
    demo_repeated_query(recording=args.recording)
    demo_similar_query()
    demo_knowledge_graph()
    demo_dashboard()


if __name__ == "__main__":
    main()
