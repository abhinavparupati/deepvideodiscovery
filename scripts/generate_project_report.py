from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import pandas as pd


def insight_line(before: float, after: float, label: str) -> str:
    if before == 0:
        return f"- {label}: baseline is zero; cannot compute relative change"
    pct = (before - after) / before * 100
    return f"- {label} improved by {pct:.1f}% ({before:.4f} -> {after:.4f})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--template", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results)
    comparison_csv = results_dir / "comparison_table.csv"
    raw_json = results_dir / "raw_data.json"

    if not comparison_csv.exists() or not raw_json.exists():
        raise FileNotFoundError("Expected results/comparison_table.csv and results/raw_data.json")

    df = pd.read_csv(comparison_csv)
    raw = json.loads(raw_json.read_text(encoding="utf-8"))

    def metric_val(metric: str, col: str) -> float:
        row = df[df["metric"] == metric].iloc[0]
        return float(row[col])

    acc_o, acc_m = metric_val("accuracy", "original"), metric_val("accuracy", "memory")
    cost_o, cost_m = metric_val("cost", "original"), metric_val("cost", "memory")
    time_o, time_m = metric_val("time", "original"), metric_val("time", "memory")

    insights = [
        insight_line(cost_o, cost_m, "Cost"),
        insight_line(time_o, time_m, "Latency"),
        insight_line(acc_o, acc_m, "Accuracy delta"),
    ]

    report_md = results_dir / "report.md"
    report_html = results_dir / "report.html"
    report_pdf = results_dir / "report.pdf"

    md = f"""# Memory-Augmented Deep Video Discovery
## Project Report

### Executive Summary
- Cost reduction: {(cost_o - cost_m) / max(cost_o, 1e-9) * 100:.1f}%
- Time savings: {(time_o - time_m) / max(time_o, 1e-9) * 100:.1f}%
- Accuracy change: {(acc_m - acc_o) * 100:.2f} points

### Methodology
- Baseline: `DVDCoreAgent`
- Memory system: episodic cache + pattern learner + knowledge graph wrapper
- Scenario source: evaluation runner outputs in `results/`

### Results
- Accuracy: original={acc_o:.4f}, memory={acc_m:.4f}
- Cost: original={cost_o:.4f}, memory={cost_m:.4f}
- Time: original={time_o:.4f}, memory={time_m:.4f}

### Analysis
{"\n".join(insights)}

### Statistical Notes
- Significance tests are not yet wired to paired sample distributions.
- Add per-query paired outputs to run t-test or Wilcoxon test.

### Limitations and Future Work
- Performance depends on memory warmup quality.
- Entity extraction is currently regex-first.
- Add robust confidence calibration and error buckets.

### Recommendations
1. Run benchmark on at least 500 queries for stable trends.
2. Track per-query token usage and enforce budget thresholds.
3. Add human evaluation for answer faithfulness.
"""

    report_md.write_text(md, encoding="utf-8")

    html = f"<html><body><pre>{md}</pre></body></html>"
    report_html.write_text(html, encoding="utf-8")

    try:
        subprocess.run(["pandoc", str(report_md), "-o", str(report_pdf)], check=True)
    except Exception:
        # Keep markdown/html artifacts if pandoc is unavailable.
        pass

    print(f"Wrote {report_md}")
    print(f"Wrote {report_html}")
    if report_pdf.exists():
        print(f"Wrote {report_pdf}")


if __name__ == "__main__":
    main()
