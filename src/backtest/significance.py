"""
Statistical significance of backtest Sharpe ratios.

A Sharpe ratio measured on ~110 daily returns is a very noisy number: its
standard error alone is roughly ``sqrt(252 / n)`` ≈ 1.5 annualized. This
module puts error bars on the headline numbers so a reader can tell whether
a strategy is distinguishable from zero, and from simply holding BTC.

Three measures per strategy, numpy-only (no scipy) so it runs in the
lightweight CI environment:

* **Annualized Sharpe** — ``mean / std(ddof=1) * sqrt(252)`` of daily
  returns, the same convention as ``src/backtest`` and ``run_pipeline.py``
  (risk-free rate 0).
* **Block-bootstrap 95% CI** — circular block bootstrap, so the short-range
  autocorrelation of daily returns is kept inside each resampled block.
* **Probabilistic Sharpe Ratio** (Bailey & López de Prado, 2012) — the
  probability that the true Sharpe exceeds a benchmark (0 by default),
  corrected for the sample's skewness and kurtosis.
* **P(beat benchmark)** — a *paired* bootstrap: every strategy is resampled
  on the same day indices, and this is the share of resamples where the
  strategy's Sharpe exceeds the benchmark strategy's (buy-and-hold).

A strategy that never moves (zero variance — e.g. a model that never takes
a position) has no defined Sharpe; every measure is NaN for it rather than
a misleading 0.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class SharpeSignificance:
    """Significance summary for one strategy."""

    strategy: str
    n_days: int
    sharpe: float
    ci_low: float
    ci_high: float
    psr: float
    p_beat_benchmark: float

    def to_dict(self) -> dict:
        return asdict(self)


def daily_returns(equity: pd.Series | np.ndarray) -> np.ndarray:
    """Simple daily returns of an equity curve, first (undefined) value dropped."""
    values = np.asarray(equity, dtype=float)
    if values.ndim != 1:
        raise ValueError("equity must be one-dimensional")
    if len(values) < 2:
        return np.array([], dtype=float)
    return values[1:] / values[:-1] - 1.0


def sharpe_ratio(returns: np.ndarray, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualized Sharpe ratio (risk-free 0). NaN when undefined (n < 2 or zero variance)."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return float("nan")
    std = r.std(ddof=1)
    if not np.isfinite(std) or std <= 1e-15:
        return float("nan")
    return float(r.mean() / std * math.sqrt(periods_per_year))


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    benchmark_sharpe: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012).

    ``PSR = Φ( (SR - SR*) * sqrt(n - 1) / sqrt(1 - γ3·SR + (γ4 - 1)/4 · SR²) )``

    where SR is the *per-period* (non-annualized) Sharpe, γ3 the skewness and
    γ4 the (non-excess) kurtosis of the returns. ``benchmark_sharpe`` is given
    annualized, like everything else in this module, and de-annualized here.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 3:
        return float("nan")
    std = r.std(ddof=1)
    if not np.isfinite(std) or std <= 1e-15:
        return float("nan")
    sr = r.mean() / std
    sr_star = benchmark_sharpe / math.sqrt(periods_per_year)
    centred = r - r.mean()
    m2 = np.mean(centred**2)
    skew = np.mean(centred**3) / m2**1.5
    kurt = np.mean(centred**4) / m2**2
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if denom_sq <= 0:
        return float("nan")
    z = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return _normal_cdf(z)


def circular_block_indices(
    n: int, block_length: int, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Index matrix (n_boot × n) for a circular block bootstrap.

    Each resample is built from blocks of ``block_length`` consecutive days,
    starting at uniform random positions and wrapping around the end.
    """
    if n < 1:
        raise ValueError("n must be positive")
    block_length = max(1, min(int(block_length), n))
    n_blocks = math.ceil(n / block_length)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_length)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return idx.reshape(n_boot, n_blocks * block_length)[:, :n]


def _sharpe_rows(samples: np.ndarray, periods_per_year: int) -> np.ndarray:
    """Annualized Sharpe of every row of a (n_boot × n) matrix; NaN where flat."""
    mean = samples.mean(axis=1)
    std = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(std > 1e-15, mean / std, np.nan)
    return sr * math.sqrt(periods_per_year)


def default_block_length(n: int) -> int:
    """Rule-of-thumb block length n^(1/3), at least 1."""
    return max(1, round(n ** (1.0 / 3.0)))


def sharpe_significance(
    equity: pd.DataFrame,
    benchmark: str | None = "buy_hold",
    n_boot: int = 2000,
    block_length: int | None = None,
    confidence: float = 0.95,
    seed: int = 42,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> list[SharpeSignificance]:
    """Significance summary for every column (strategy) of an equity-curve table.

    ``equity`` holds one column per strategy, one row per day, values are
    portfolio values (any starting level). All strategies are resampled on
    the *same* bootstrap indices so ``p_beat_benchmark`` is a paired
    comparison. If ``benchmark`` is None or not a column, that measure is NaN.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if equity.shape[1] == 0:
        raise ValueError("equity has no strategy columns")
    rets = {col: daily_returns(equity[col].to_numpy()) for col in equity.columns}
    n = len(next(iter(rets.values())))
    if n < 3:
        raise ValueError("need at least 4 equity values (3 returns) per strategy")

    rng = np.random.default_rng(seed)
    idx = circular_block_indices(n, block_length or default_block_length(n), n_boot, rng)
    boot = {col: _sharpe_rows(r[idx], periods_per_year) for col, r in rets.items()}

    alpha = (1.0 - confidence) / 2.0
    bench_boot = boot.get(benchmark) if benchmark is not None else None
    results = []
    for col, r in rets.items():
        sr = sharpe_ratio(r, periods_per_year)
        if np.isnan(sr):
            lo = hi = psr = p_beat = float("nan")
        else:
            valid = boot[col][~np.isnan(boot[col])]
            lo, hi = (float(v) for v in np.quantile(valid, [alpha, 1.0 - alpha]))
            psr = probabilistic_sharpe_ratio(r, 0.0, periods_per_year)
            if bench_boot is None or col == benchmark:
                p_beat = float("nan")
            else:
                pair = ~np.isnan(boot[col]) & ~np.isnan(bench_boot)
                p_beat = float(np.mean(boot[col][pair] > bench_boot[pair])) if pair.any() else float("nan")
        results.append(SharpeSignificance(col, n, sr, lo, hi, psr, p_beat))
    return results


def to_frame(results: list[SharpeSignificance]) -> pd.DataFrame:
    """Results as a DataFrame, one row per strategy."""
    return pd.DataFrame([r.to_dict() for r in results])


def to_markdown(results: list[SharpeSignificance], benchmark: str | None = "buy_hold") -> str:
    """Render results as a GitHub-flavoured markdown table."""

    def fmt(x: float, pct: bool = False) -> str:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "—"
        return f"{x * 100:.1f}%" if pct else f"{x:.2f}"

    beat_label = f"P(beat {benchmark})" if benchmark else "P(beat benchmark)"
    lines = [
        f"| Strategy | Days | Sharpe | CI low | CI high | PSR (SR>0) | {beat_label} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.strategy} | {r.n_days} | {fmt(r.sharpe)} | {fmt(r.ci_low)} | "
            f"{fmt(r.ci_high)} | {fmt(r.psr, pct=True)} | {fmt(r.p_beat_benchmark, pct=True)} |"
        )
    return "\n".join(lines)
