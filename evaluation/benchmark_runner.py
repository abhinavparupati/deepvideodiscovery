from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from evaluation.compare_systems import SystemEvaluator
from evaluation.visualize_results import (
    generate_html_report,
    plot_accuracy_comparison,
    plot_cost_comparison,
    plot_learning_curve,
    plot_memory_stats,
)


def _resolve_default_paths(dataset: str):
    # Lightweight defaults for local repository structure, support both lvbench and expanded.
    video_id = "PQFQ-3d2J-8"
    caption = f"video_database/{video_id}/captions/captions.json"
    db = f"video_database/{video_id}/database.json"
    
    # Use expanded dataset if available, otherwise fall back to lvbench
    if dataset == "expanded":
        queries = "evaluation/expanded_queries.json"
        gt = "evaluation/expanded_ground_truth.json"
    else:
        queries = f"evaluation/{dataset}_queries.json"
        gt = f"evaluation/{dataset}_ground_truth.json"
    
    return queries, gt, db, caption, video_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Original DVD vs Memory-Augmented DVD")
    parser.add_argument("--dataset", default="expanded", choices=["lvbench", "expanded"])
    parser.add_argument("--num_queries", type=int, default=55)
    parser.add_argument("--scenario", choices=["cold_start", "repeated", "realistic"], default="realistic")
    parser.add_argument("--max_iterations", type=int, default=6)
    parser.add_argument("--fast_mode", action="store_true", help="Run with concise progress output (no quality trade-offs)")
    parser.add_argument("--skip_original", action="store_true", help="Skip baseline original-system runs for quick memory-system scaling checks")
    parser.add_argument("--verbose", action="store_true", help="Print per-query debug logs")
    parser.add_argument("--output", default="results/")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    plot_dir = os.path.join(args.output, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    raw_json = os.path.join(args.output, "raw_data.json")
    if args.resume and os.path.exists(raw_json):
        with open(raw_json, "r", encoding="utf-8") as handle:
            report = json.load(handle)
    else:
        queries, gt, db, caption, video_id = _resolve_default_paths(args.dataset)
        # Keep model behavior/fidelity unchanged; runtime should be controlled
        # by --num_queries, not by lowering reasoning depth.
        max_iterations = args.max_iterations
        evaluator = SystemEvaluator(
            queries,
            gt,
            db,
            caption,
            max_iterations=max_iterations,
            verbose=args.verbose,
        )
        report = evaluator.run_evaluation(
            scenario=args.scenario,
            video_id=video_id,
            target_count=args.num_queries,
            skip_original=args.skip_original,
            reuse_exact_queries=False,
            fast_profile=False,
        )
        with open(raw_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    table = pd.DataFrame(
        [
            {
                "metric": "accuracy",
                "original": report["accuracy"]["original"],
                "memory": report["accuracy"]["memory"],
            },
            {
                "metric": "cost",
                "original": report["cost"]["original"],
                "memory": report["cost"]["memory"],
            },
            {
                "metric": "time",
                "original": report["time"]["original"],
                "memory": report["time"]["memory"],
            },
        ]
    )
    table.to_csv(os.path.join(args.output, "comparison_table.csv"), index=False)

    plot_cost_comparison(report, plot_dir)
    plot_learning_curve(report, plot_dir)
    plot_accuracy_comparison(report, plot_dir)
    plot_memory_stats(report, plot_dir)
    generate_html_report(report, os.path.join(args.output, "report.html"))

    print("Benchmark complete.")
    print(f"Artifacts written to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
