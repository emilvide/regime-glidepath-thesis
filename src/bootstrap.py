"""Moving block bootstrap of the 2000-2026 history (section 6.1.2).

Builds 504-month working lives from blocks of consecutive calendar months. Each drawn month carries all asset
returns, the loan rate, inflation and the signals of that month, so the link between signal and return is kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, portfolio

HORIZON_YEARS = 42
HORIZON_MONTHS = HORIZON_YEARS * 12
BLOCK_LENGTH = 36


def _block_start_indices(
    n_obs: int, block_length: int, n_blocks: int, rng: np.random.Generator
) -> np.ndarray:
    """Random starting months of the blocks, chosen so that every block lies within the data."""
    if block_length > n_obs:
        raise ValueError(f"block_length ({block_length}) exceeds available months ({n_obs})")
    max_start = n_obs - block_length
    return rng.integers(0, max_start + 1, size=n_blocks)


def sample_month_indices(
    n_obs: int,
    n_paths: int = 1000,
    horizon_months: int = HORIZON_MONTHS,
    block_length: int = BLOCK_LENGTH,
    seed: int | None = None,
) -> np.ndarray:
    """The historical months behind each simulated month: for each path, blocks of consecutive months are drawn and
    joined until the working life (504 months) is covered."""
    n_blocks = -(-horizon_months // block_length)
    rng = np.random.default_rng(seed)
    indices = np.empty((n_paths, horizon_months), dtype=int)
    for p in range(n_paths):
        starts = _block_start_indices(n_obs, block_length, n_blocks, rng)
        blocks = [np.arange(s, s + block_length) for s in starts]
        indices[p] = np.concatenate(blocks)[:horizon_months]
    return indices


def generate_paths(
    returns: pd.DataFrame | None = None,
    n_paths: int = 1000,
    horizon_months: int = HORIZON_MONTHS,
    block_length: int = BLOCK_LENGTH,
    seed: int | None = None,
) -> np.ndarray:
    """Simulated asset returns: every asset's return in the drawn historical months."""
    returns = data.load_returns_hedged() if returns is None else returns
    values = returns.to_numpy()
    indices = sample_month_indices(len(values), n_paths, horizon_months, block_length, seed)
    return values[indices]


def calendar_month_series(
    returns: pd.DataFrame | None = None,
    rates: pd.DataFrame | None = None,
    labels: pd.Series | None = None,
    bond_labels: pd.Series | None = None,
    inflation: pd.Series | None = None,
    reentry_months: int | None = None,
) -> dict[str, np.ndarray]:
    """Everything a strategy needs from a historical month besides the returns: the loan rate, the inflation and the
    signals of momentum, Consensus and volatility control. The signals are kept from history, not recomputed."""
    returns = data.load_returns_hedged() if returns is None else returns
    rates = data.load_rates() if rates is None else rates
    labels = portfolio.load_labels() if labels is None else labels
    out = {
        "cibor_md": rates.loc[returns.index, "cibor_md"].to_numpy(dtype=float),
        "signal_b": portfolio.momentum_signals(returns[portfolio.EQUITY_MOMENTUM_TICKER]),
        "signal_c": portfolio.signal_labels(labels, returns.index),
        "label": labels.reindex(returns.index).to_numpy(dtype=float),
    }
    if bond_labels is not None:
        out["signal_bond"] = portfolio.signal_labels(bond_labels, returns.index)
        out["bond_label"] = bond_labels.reindex(returns.index).to_numpy(dtype=float)
    if inflation is not None:
        out["signal_inflation"] = portfolio.signal_labels(inflation, returns.index)
    if reentry_months is not None:
        out["signal_reentry"] = portfolio.trailing_positive(returns[portfolio.EQUITY_MOMENTUM_TICKER], reentry_months)
    return out


def generate_signal_paths(
    returns: pd.DataFrame | None = None,
    rates: pd.DataFrame | None = None,
    labels: pd.Series | None = None,
    n_paths: int = 1000,
    horizon_months: int = HORIZON_MONTHS,
    block_length: int = BLOCK_LENGTH,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Simulated returns, rates, inflation and signals, all drawn from the same historical months."""
    returns = data.load_returns_hedged() if returns is None else returns
    series = calendar_month_series(returns, rates, labels)
    indices = sample_month_indices(len(returns), n_paths, horizon_months, block_length, seed)
    out = {"indices": indices, "returns": returns.to_numpy()[indices]}
    out.update({name: values[indices] for name, values in series.items()})
    return out


def pooled_correlation(paths: np.ndarray) -> np.ndarray:
    n_paths, n_months, n_assets = paths.shape
    pooled = paths.reshape(n_paths * n_months, n_assets)
    return np.corrcoef(pooled, rowvar=False)


if __name__ == "__main__":
    hist_returns = data.load_returns_hedged()
    paths = generate_paths(hist_returns, n_paths=2000, seed=0)
    hist_corr = hist_returns.corr().to_numpy()
    boot_corr = pooled_correlation(paths)
    max_diff = np.abs(hist_corr - boot_corr).max()
    print(f"Generated {paths.shape[0]} paths of {paths.shape[1]} months, {paths.shape[2]} assets.")
    print(f"Max abs correlation difference vs history: {max_diff:.4f}")
