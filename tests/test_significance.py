"""Tests for src/backtest/significance.py and scripts/backtest_significance.py."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import backtest_significance as cli  # noqa: E402

from src.backtest.significance import (  # noqa: E402
    circular_block_indices,
    daily_returns,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_significance,
    to_frame,
    to_markdown,
)


def _equity(returns: np.ndarray) -> np.ndarray:
    return np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(returns))])


def _frame(**cols: np.ndarray) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    idx = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame(cols, index=pd.Index(idx, name="date"))


def test_daily_returns_simple():
    np.testing.assert_allclose(daily_returns([100.0, 110.0, 99.0]), [0.10, -0.10])
    assert daily_returns([1.0]).size == 0


def test_sharpe_ratio_matches_definition_and_flat_is_nan():
    r = np.array([0.01, -0.02, 0.015, 0.005, -0.004])
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)
    assert math.isnan(sharpe_ratio(np.zeros(10)))
    assert math.isnan(sharpe_ratio(np.array([0.01])))


def test_psr_known_answer_two_point_distribution():
    # Alternating m+a, m-a: skew 0, kurtosis 1, so the PSR denominator is 1
    # and PSR = Phi(SR * sqrt(n-1)). With m=0.001, a=0.01, n=100:
    # SR = 0.1 * sqrt(99/100), z = SR * sqrt(99) = 0.99, Phi(0.99) = 0.838913.
    n, m, a = 100, 0.001, 0.01
    r = m + a * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    assert probabilistic_sharpe_ratio(r) == pytest.approx(0.838913, abs=1e-5)


def test_psr_is_half_when_benchmark_equals_sample_sharpe():
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.02, 200)
    assert probabilistic_sharpe_ratio(r, benchmark_sharpe=sharpe_ratio(r)) == pytest.approx(0.5)


def test_circular_block_indices_shape_range_and_contiguity():
    idx = circular_block_indices(10, 3, 50, np.random.default_rng(0))
    assert idx.shape == (50, 10)
    assert idx.min() >= 0 and idx.max() <= 9
    # Within a block, consecutive positions step by 1 modulo n.
    steps = (idx[:, 1:3] - idx[:, 0:2]) % 10
    assert np.all(steps == 1)


def test_pure_noise_ci_straddles_zero():
    rng = np.random.default_rng(123)
    r = rng.normal(0.0, 0.02, 250)
    r = r - r.mean()  # exactly zero mean, so the true Sharpe is 0
    res = sharpe_significance(_frame(noise=_equity(r)), benchmark=None, seed=0)[0]
    assert res.ci_low < 0 < res.ci_high
    assert 0.3 < res.psr < 0.7


def test_strong_drift_ci_excludes_zero():
    rng = np.random.default_rng(7)
    r = rng.normal(0.01, 0.01, 250)  # daily Sharpe ~1, annualized ~16
    res = sharpe_significance(_frame(trend=_equity(r)), benchmark=None, seed=0)[0]
    assert res.ci_low > 0
    assert res.psr > 0.999
    assert res.ci_low <= res.sharpe <= res.ci_high


def test_paired_comparison_dominating_and_identical():
    rng = np.random.default_rng(3)
    bench = rng.normal(0.001, 0.02, 120)
    df = _frame(
        buy_hold=_equity(bench),
        better=_equity(bench + 0.002),  # same volatility, higher mean every resample
        same=_equity(bench),
    )
    out = {r.strategy: r for r in sharpe_significance(df, benchmark="buy_hold", seed=0)}
    assert out["better"].p_beat_benchmark == 1.0
    assert out["same"].p_beat_benchmark == 0.0  # never strictly greater
    assert math.isnan(out["buy_hold"].p_beat_benchmark)


def test_flat_strategy_is_nan_not_zero_and_renders_dash():
    rng = np.random.default_rng(5)
    df = _frame(flat=np.ones(60), live=_equity(rng.normal(0.001, 0.02, 59)))
    results = sharpe_significance(df, benchmark="live", seed=0)
    flat = results[0]
    assert all(math.isnan(v) for v in (flat.sharpe, flat.ci_low, flat.ci_high, flat.psr,
                                       flat.p_beat_benchmark))
    table = to_markdown(results, "live")
    assert "| flat | 59 | — | — | — | — | — |" in table


def test_same_seed_is_deterministic_and_seed_matters():
    rng = np.random.default_rng(9)
    df = _frame(a=_equity(rng.normal(0.001, 0.02, 100)), b=_equity(rng.normal(0, 0.02, 100)))
    first = to_frame(sharpe_significance(df, benchmark="b", seed=11))
    pd.testing.assert_frame_equal(first, to_frame(sharpe_significance(df, benchmark="b", seed=11)))
    other = to_frame(sharpe_significance(df, benchmark="b", seed=12))
    assert first.loc[0, "ci_low"] != other.loc[0, "ci_low"]


def test_rejects_too_short_input():
    with pytest.raises(ValueError):
        sharpe_significance(_frame(a=np.array([1.0, 1.1, 1.2])))


def test_cli_on_committed_outputs(tmp_path, capsys):
    out_csv = tmp_path / "sig.csv"
    assert cli.main(["--seed", "3", "--n-boot", "500", "--out", str(out_csv)]) == 0
    printed = capsys.readouterr().out
    equity = pd.read_csv(cli.DEFAULT_INPUT, index_col=0)
    for col in equity.columns:
        assert f"| {col} |" in printed
    table = pd.read_csv(out_csv)
    assert list(table["strategy"]) == list(equity.columns)
    defined = table.dropna(subset=["sharpe"])
    assert (defined["ci_low"] <= defined["sharpe"]).all()
    assert (defined["sharpe"] <= defined["ci_high"]).all()


def test_cli_missing_input_returns_2(tmp_path):
    assert cli.main(["--input", str(tmp_path / "nope.csv")]) == 2
