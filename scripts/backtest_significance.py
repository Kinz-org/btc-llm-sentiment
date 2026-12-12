"""Is the Sharpe real? Bootstrap confidence intervals for the backtest results.

Reads an equity-curve table (default: outputs/portfolio_values_over_time.csv,
one column per strategy) and prints, per strategy, the annualized Sharpe, a
circular-block-bootstrap confidence interval, the Probabilistic Sharpe Ratio
against zero, and the paired-bootstrap probability of beating buy-and-hold.

Needs numpy and pandas only; no model, no network.

Usage:
    python scripts/backtest_significance.py
    python scripts/backtest_significance.py --seed 7 --n-boot 5000 --out sig.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.significance import sharpe_significance, to_frame, to_markdown

DEFAULT_INPUT = ROOT / "outputs" / "portfolio_values_over_time.csv"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                   help="CSV with a date column first, then one equity column per strategy")
    p.add_argument("--benchmark", default="buy_hold",
                   help="strategy column to compare against (default: buy_hold)")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    p.add_argument("--block-length", type=int, default=None,
                   help="bootstrap block length in days (default: n^(1/3))")
    p.add_argument("--confidence", type=float, default=0.95, help="CI level (default 0.95)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--out", type=Path, default=None, help="also write the table as CSV")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        print(f"error: {args.input} not found - run the pipeline first", file=sys.stderr)
        return 2
    equity = pd.read_csv(args.input, index_col=0)
    benchmark = args.benchmark if args.benchmark in equity.columns else None
    if args.benchmark and benchmark is None:
        print(f"warning: benchmark '{args.benchmark}' not in {list(equity.columns)}",
              file=sys.stderr)
    results = sharpe_significance(
        equity,
        benchmark=benchmark,
        n_boot=args.n_boot,
        block_length=args.block_length,
        confidence=args.confidence,
        seed=args.seed,
    )
    pct = round(args.confidence * 100)
    print(f"Sharpe significance - {args.input.name}, {results[0].n_days} daily returns, "
          f"{args.n_boot} block-bootstrap resamples, seed {args.seed}, {pct}% CI\n")
    print(to_markdown(results, benchmark))
    flat = [r.strategy for r in results if r.sharpe != r.sharpe]
    if flat:
        print(f"\n— : undefined, the equity never moves ({', '.join(flat)}).")
    if args.out:
        to_frame(results).to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
