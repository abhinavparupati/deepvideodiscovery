from __future__ import annotations

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/comparison_table.csv")
    parser.add_argument("--out", default="results/performance_table.tex")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    tex = df.to_latex(index=False, float_format=lambda x: f"{x:.4f}")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
