from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/presentation_outline.md")
    args = parser.parse_args()

    content = """# Memory-Augmented DVD Presentation Outline

## Slide 1: Problem
- Long-video QA is expensive and slow.

## Slide 2: Approach
- Episodic memory
- Pattern learning
- Knowledge graph

## Slide 3: System Diagram
- Use diagrams/architecture.png

## Slide 4: Results
- Use results/comparison_table.csv
- Use plots/learning_curve.png

## Slide 5: Demo
- Run demo/live_demo.py

## Slide 6: Limitations and Future Work
- External DB dependency
- Better entity extraction
"""
    Path(args.out).write_text(content, encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
