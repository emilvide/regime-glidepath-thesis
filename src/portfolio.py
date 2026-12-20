"""Portfolio weights and returns of the strategies (section 6.1.1).

Strategy A is the benchmark glide path, B momentum, C a regime model (Consensus in the main results) and D
volatility control. A tilt moves the equity share by up to the band between tradable equities and government and
mortgage bonds (credit for the rest of a tilt up), and the PAL tax and trading costs are applied.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import data, model_variants

GOVT_TICKERS = ("NYKRINDX", "LEATTREU")
LOAN_TICKER = data.LOAN_TICKER
EQUITY_TICKERS = ("GDDUWI", "GDUEEGF")
CREDIT_TICKERS = ("LGCPTRUU", "LG30TRUU", "JPEIGLBL")
ALT_TICKERS = ("LPX50TR", "NMX30UT", "RUGL")
EQUITY_MOMENTUM_TICKER = "GDDUWI"

CALM, STRESSED = 0, 1


PAL_RATE = 0.153


def path_year_ends(n_months: int) -> np.ndarray:
    """The months in which the PAL tax is settled on a simulated path: every twelfth month and the last."""
    out = (np.arange(n_months) + 1) % 12 == 0
    out[-1] = True
    return out


def calendar_year_ends(dates) -> np.ndarray:
    """The months in which the PAL tax is settled on the historical path: each December and the last month."""
    out = np.asarray(pd.DatetimeIndex(dates).month == 12)
    out[-1] = True
    return out


def tax_inputs(ctx: dict) -> dict:
    """The inputs for the PAL tax and the price level of a simulation."""
    return {"initial_value": ctx.get("initial_value", 0.0), "tax_year_end": ctx.get("tax_year_end"),
            "inflation": ctx.get("inflation")}


def price_levels(inflation, indices) -> np.ndarray | None:
    """The Danish price level along a path, from the inflation of the drawn months, used to state wealth in real
    2024 DKK."""
    if inflation is None:
        return None
    return np.cumprod(1 + np.asarray(inflation, dtype=float)[np.asarray(indices)], axis=-1)


def pal_accumulate(monthly, contributions, initial_value: float = 0.0, year_end=None,
                   rate: float | None = None, price_level=None) -> dict:
    """Wealth along each path with the PAL tax of 15.3% on each year's nominal gain, losses carried forward as a credit
    and lost at retirement, contributions added each month (section 4.3)."""
    monthly = np.asarray(monthly, dtype=float)
    squeeze = monthly.ndim == 1
    monthly = np.atleast_2d(monthly)
    n_paths, n_months = monthly.shape
    contributions = np.broadcast_to(np.asarray(contributions, dtype=float), (n_months,))
    year_end = path_year_ends(n_months) if year_end is None else np.asarray(year_end, dtype=bool)
    if len(year_end) != n_months:
        raise ValueError("pal_accumulate: year_end needs one entry per month")
    rate = PAL_RATE if rate is None else rate
    level = None if price_level is None else np.broadcast_to(np.asarray(price_level, dtype=float), (n_paths, n_months))
    paid_in = np.broadcast_to(contributions, (n_paths, n_months)) if level is None else contributions * level
    value = np.full(n_paths, float(initial_value))
    gain = np.zeros(n_paths)
    credit = np.zeros(n_paths)
    after = monthly.copy()
    wealth = np.empty((n_paths, n_months))
    tax = np.zeros((n_paths, n_months))
    for m in range(n_months):
        start = value
        gain = gain + start * monthly[:, m]
        value = value * (1 + monthly[:, m])
        if year_end[m]:
            due = rate * gain
            offset = np.minimum(np.maximum(due, 0.0), credit)
            paid = np.maximum(due, 0.0) - offset
            credit = credit - offset + np.maximum(-due, 0.0)
            value = value - paid
            after[:, m] = monthly[:, m] - np.divide(paid, start, out=np.zeros(n_paths), where=start != 0)
            tax[:, m] = paid
            gain = np.zeros(n_paths)
        value = value + paid_in[:, m]
        wealth[:, m] = value
    if level is not None:
        value, credit = value / level[:, -1], credit / level[:, -1]
        wealth, tax = wealth / level, tax / level
    out = {"monthly": after, "end_value": value, "wealth": wealth, "tax": tax, "tax_paid": tax.sum(axis=1),
           "credit_unused": credit}
    if squeeze:
        out = {k: v[0] for k, v in out.items()}
    return out


def preferred_labels(name: str | None = None) -> Path:
    return model_variants.labels_path(name)


def govt_financed_at_cibor(weights: pd.Series, returns_row: pd.Series, cibor_md: float) -> float:
    govt = list(GOVT_TICKERS)
    w_govt = weights[govt].sum()
    if w_govt < 0:
        return w_govt * cibor_md
    return (weights[govt] * returns_row[govt]).sum()


def portfolio_month_return(weights: pd.Series, returns_row: pd.Series, cibor_md: float) -> float:
    """The portfolio's return in one month for given weights, with the loan costing one-month CIBOR."""
    other = [t for t in weights.index if t not in GOVT_TICKERS and t != LOAN_TICKER]
    r = (weights[other] * returns_row[other]).sum()
    r += govt_financed_at_cibor(weights, returns_row, cibor_md)
    r += weights.get(LOAN_TICKER, 0.0) * cibor_md
    return r


def simulate_strategy_a(
    age: int,
    year: int,
    returns: pd.DataFrame | None = None,
    rates: pd.DataFrame | None = None,
    glidepath: pd.DataFrame | None = None,
    contributions: pd.DataFrame | None = None,
    initial_value: float = 1.0,
    months: int = 12,
) -> dict:
    returns = data.load_returns_hedged() if returns is None else returns
    rates = data.load_rates() if rates is None else rates
    glidepath = data.load_model_glidepath() if glidepath is None else glidepath
    contributions = data.load_pensionsbidrag() if contributions is None else contributions

    weights = glidepath.loc[age]
    monthly_contribution = contributions.loc[age, "pension_pr_maaned"]

    year_returns = returns.loc[(returns.index.year == year) & (returns.index.month <= months)]
    if len(year_returns) != months:
        raise ValueError(f"expected {months} months of returns for {year}, got {len(year_returns)}")

    monthly_returns = []
    value = initial_value
    for date, returns_row in year_returns.iterrows():
        cibor_md = rates.loc[date, "cibor_md"]
        r = portfolio_month_return(weights, returns_row, cibor_md)
        monthly_returns.append(r)
        value = value * (1 + r) + monthly_contribution

    annual_return = float(np.prod([1 + r for r in monthly_returns]) - 1)
    return {
        "age": age,
        "year": year,
        "monthly_returns": monthly_returns,
        "annual_return": annual_return,
        "end_value": value,
    }


RISK_TICKERS = ("GDDUWI", "GDUEEGF", "LG30TRUU", "JPEIGLBL")
SAFE_TICKERS = ("LEATTREU", "NYKRINDX", "LGCPTRUU")
RISK_TILTS = ("risk_a", "risk_b")


def risk_tilt() -> str | None:
    found = model_variants.tilt_setting()
    if found is not None and found not in RISK_TILTS:
        raise ValueError(f"unknown tilt mechanics {found!r}; known: {', '.join(RISK_TILTS)}")
    return found


def risk_bucket_move(benchmark_weights: pd.Series, delta: float, risk: str) -> float:
    if risk == "risk_a":
        return delta
    if risk == "risk_b":
        r = benchmark_weights[list(RISK_TICKERS)].sum()
        return delta * r / benchmark_weights[list(EQUITY_TICKERS)].sum()
    raise ValueError(f"unknown tilt mechanics {risk!r}; known: {', '.join(RISK_TILTS)}")


def risk_tilted_weights(benchmark_weights: pd.Series, delta: float, risk: str) -> pd.Series:
    if delta == 0:
        return benchmark_weights.copy()
    risk_assets, safe_assets = list(RISK_TICKERS), list(SAFE_TICKERS)
    r, s_ = benchmark_weights[risk_assets].sum(), benchmark_weights[safe_assets].sum()
    move = risk_bucket_move(benchmark_weights, delta, risk)
    weights = benchmark_weights.copy()
    weights[risk_assets] = benchmark_weights[risk_assets] * (r + move) / r
    weights[safe_assets] = benchmark_weights[safe_assets] * (s_ - move) / s_
    return weights


def risk_tilt_limits(benchmark_weights: pd.Series, risk: str) -> tuple[float, float]:
    r = benchmark_weights[list(RISK_TICKERS)].sum()
    s_ = benchmark_weights[list(SAFE_TICKERS)].sum()
    if risk == "risk_a":
        return float(s_), float(r)
    b_eq = benchmark_weights[list(EQUITY_TICKERS)].sum()
    return float(s_ * b_eq / r), float(b_eq)


def design_credit_first(name: str | None = None) -> bool:
    return model_variants.design(name) == model_variants.PRE_DESIGN


def tilted_weights(benchmark_weights: pd.Series, delta: float, govt_first: bool = False,
                   credit_first: bool = False, risk: str | None = None) -> pd.Series:
    """The weights after a tilt of delta percentage points of equities: tradable equities scaled to their new total,
    the other side taken from government and mortgage bonds (and from credit when these run out on a tilt up),
    alternatives and the loan unchanged (section 6.1.1)."""
    if risk is not None:
        if credit_first or govt_first:
            raise ValueError("the risk-bucket tilt has no credit-first or government-first version")
        return risk_tilted_weights(benchmark_weights, delta, risk)
    if delta == 0:
        return benchmark_weights.copy()

    b_eq = benchmark_weights[list(EQUITY_TICKERS)].sum()
    b_credit = benchmark_weights[list(CREDIT_TICKERS)].sum()

    weights = benchmark_weights.copy()
    weights[list(EQUITY_TICKERS)] = benchmark_weights[list(EQUITY_TICKERS)] * (b_eq + delta) / b_eq

    if credit_first and govt_first and delta < 0:
        raise ValueError("govt_first applies to a positive tilt")
    if credit_first and not govt_first:
        credit_offset = min(delta, b_credit)
    elif delta > 0:
        b_govt = benchmark_weights[list(GOVT_TICKERS)].sum()
        credit_offset = delta - min(delta, b_govt)
    else:
        credit_offset = 0.0
    if credit_offset != 0:
        weights[list(CREDIT_TICKERS)] = benchmark_weights[list(CREDIT_TICKERS)] * (1 - credit_offset / b_credit)

    govt_offset = delta - credit_offset
    if govt_offset != 0:
        govt = list(GOVT_TICKERS)
        b_govt = benchmark_weights[govt].sum()
        weights[govt] = benchmark_weights[govt] * (1 - govt_offset / b_govt)

    return weights


def cash_weights(benchmark_weights: pd.Series, delta: float) -> pd.Series:
    if delta > 0:
        raise ValueError("the cash destination applies to a negative tilt")
    if delta == 0:
        return benchmark_weights.copy()
    b_eq = benchmark_weights[list(EQUITY_TICKERS)].sum()
    weights = benchmark_weights.copy()
    weights[list(EQUITY_TICKERS)] = benchmark_weights[list(EQUITY_TICKERS)] * (b_eq + delta) / b_eq
    weights[LOAN_TICKER] = benchmark_weights[LOAN_TICKER] - delta
    return weights


def tilt_limits(benchmark_weights: pd.Series, risk: str | None = None) -> tuple[float, float]:
    """The largest tilt up and down the benchmark allows at an age, with no weight below zero."""
    if risk is not None:
        return risk_tilt_limits(benchmark_weights, risk)
    up = benchmark_weights[list(CREDIT_TICKERS)].sum() + benchmark_weights[list(GOVT_TICKERS)].sum()
    down = benchmark_weights[list(EQUITY_TICKERS)].sum()
    return float(up), float(down)


def achievable_delta(benchmark_weights: pd.Series, delta: float, risk: str | None = None) -> float:
    """The requested tilt capped at the limits of the portfolio (never binding at the 5pp band)."""
    up, down = tilt_limits(benchmark_weights, risk)
    if delta > 0:
        return min(delta, up)
    if delta < 0:
        return max(delta, -down)
    return delta


def trailing_return(series: pd.Series, date, months: int) -> float:
    prior = series.loc[series.index < date]
    if len(prior) < months:
        raise ValueError(f"need at least {months} months of history before {date}, have {len(prior)}")
    window = prior.iloc[-months:]
    return float(np.prod(1 + window) - 1)


def strategy_b_delta(gdduwi_returns: pd.Series, date, delta_max: float) -> float:
    r3 = trailing_return(gdduwi_returns, date, months=3)
    return float(np.sign(r3)) * delta_max


def simulate_strategy_b(
    age: int,
    year: int,
    delta_max: float = 0.05,
    returns: pd.DataFrame | None = None,
    rates: pd.DataFrame | None = None,
    glidepath: pd.DataFrame | None = None,
    contributions: pd.DataFrame | None = None,
    initial_value: float = 1.0,
    initial_weights: pd.Series | None = None,
) -> dict:
    returns = data.load_returns_hedged() if returns is None else returns
    rates = data.load_rates() if rates is None else rates
    glidepath = data.load_model_glidepath() if glidepath is None else glidepath
    contributions = data.load_pensionsbidrag() if contributions is None else contributions

    benchmark_weights = glidepath.loc[age]
    monthly_contribution = contributions.loc[age, "pension_pr_maaned"]
    gdduwi_returns = returns[EQUITY_MOMENTUM_TICKER]

    year_returns = returns.loc[returns.index.year == year]
    if len(year_returns) != 12:
        raise ValueError(f"expected 12 months of returns for {year}, got {len(year_returns)}")

    prev_weights = benchmark_weights if initial_weights is None else initial_weights

    monthly_returns = []
    turnovers = []
    deltas = []
    value = initial_value
    for date, returns_row in year_returns.iterrows():
        delta = strategy_b_delta(gdduwi_returns, date, delta_max)
        weights = tilted_weights(benchmark_weights, delta, credit_first=design_credit_first())
        turnover = 0.5 * (weights - prev_weights).abs().sum()

        cibor_md = rates.loc[date, "cibor_md"]
        r = portfolio_month_return(weights, returns_row, cibor_md)

        monthly_returns.append(r)
        turnovers.append(turnover)
        deltas.append(delta)
        value = value * (1 + r) + monthly_contribution
        prev_weights = weights

    annual_return = float(np.prod([1 + r for r in monthly_returns]) - 1)
    return {
        "age": age,
        "year": year,
        "monthly_returns": monthly_returns,
        "turnover": turnovers,
        "deltas": deltas,
        "annual_return": annual_return,
        "end_value": value,
        "end_weights": prev_weights,
    }


def momentum_signals(gdduwi_returns) -> np.ndarray:
    """Momentum's signal for each month: the sign of MSCI World's return over the three months before it."""
    r = np.asarray(gdduwi_returns, dtype=float)
    signals = np.full(len(r), np.nan)
    for m in range(3, len(r)):
        signals[m] = np.sign(np.prod(1 + r[m - 3 : m]) - 1)
    return signals


def strategy_b_deltas(signals, delta_max: float) -> np.ndarray:
    """Momentum's tilt: up by the band after a positive signal, down after a negative one."""
    signals = np.asarray(signals, dtype=float)
    return np.where(np.isnan(signals), 0.0, signals * delta_max)


def trailing_positive(returns, months: int) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    out = np.full(len(r), np.nan)
    for m in range(months, len(r)):
        out[m] = float(np.prod(1 + r[m - months : m]) - 1 > 0)
    return out


def reentry_signals(signals, positive) -> np.ndarray:
    signals = np.asarray(signals, dtype=float)
    positive = np.broadcast_to(np.asarray(positive, dtype=float), signals.shape)
    stressed = signals == STRESSED
    out = np.where(np.isnan(signals), np.nan, float(CALM))
    for m in range(signals.shape[-1]):
        if m == 0:
            out_now = stressed[..., 0]
        else:
            first = stressed[..., m] & ~stressed[..., m - 1]
            stay = stressed[..., m] & (out[..., m - 1] == STRESSED) & (positive[..., m] != 1)
            out_now = first | stay
        out[..., m] = np.where(out_now, float(STRESSED), out[..., m])
    return out


def trend_stress_signals(signals, positive) -> np.ndarray:
    signals = np.asarray(signals, dtype=float)
    positive = np.broadcast_to(np.asarray(positive, dtype=float), signals.shape)
    return np.where((signals == STRESSED) & (positive == 1), float(CALM), signals)


def unit_rule(shares, positive, rule) -> np.ndarray:
    shares = np.asarray(shares, dtype=float)
    level, n = share_levels(shares)
    missing = np.isnan(shares)
    units = [rule(np.where(missing, np.nan, (level >= j).astype(float)), positive) for j in range(1, n + 1)]
    return np.where(missing, np.nan, np.mean(units, axis=0))


def load_inflation_flags(name: str | None = None) -> pd.Series | None:
    flag = model_variants.inflation_flag(name)
    return None if flag is None else data.load_inflation()[flag].astype(float)


def rule_inputs(name: str | None = None) -> dict:
    bond = model_variants.bond_labels_path(name)
    return {"bond_labels": None if bond is None else load_labels(bond),
            "inflation": load_inflation_flags(name), "reentry_months": model_variants.trailing_months(name)}


def c_states(signals, series: dict, name: str | None = None) -> np.ndarray:
    rule = (reentry_signals if model_variants.reentry(name) is not None
            else trend_stress_signals if model_variants.trend_stress(name) is not None else None)
    if rule is not None and model_variants.scaled(name):
        signals = unit_rule(signals, series["signal_reentry"], rule)
    elif rule is not None:
        signals = rule(signals, series["signal_reentry"])
    return strategy_c_states(signals, model_variants.destination(name), series.get("signal_bond"),
                             series.get("signal_inflation"), scaled=model_variants.scaled(name))


def load_bond_labels() -> pd.Series | None:
    path = model_variants.bond_labels_path()
    return None if path is None else load_labels(path)


STRESSED_SHARES = (0.0, 1 / 3, 2 / 3, 1.0)


def load_labels(path: Path | str | None = None) -> pd.Series:
    """Monthly regime labels (0 calm, 1 stressed) of a regime model."""
    if path is None and model_variants.scaled():
        path = preferred_labels()
        share = pd.read_csv(path, index_col="Date", parse_dates=True)["stressed_share"]
        n = len(model_variants.members())
        if not np.isclose(share.dropna().to_numpy()[:, None] * n, np.arange(n + 1)).any(axis=1).all():
            raise ValueError(f"stressed shares in {path} must be multiples of 1/{n} in [0, 1]")
        return share.astype(float)
    path = preferred_labels() if path is None else path
    labels = pd.read_csv(path, index_col="Date", parse_dates=True)["label"]
    if not labels.dropna().isin([CALM, STRESSED]).all():
        raise ValueError(f"labels in {path} must be {CALM} (calm) or {STRESSED} (stressed)")
    return labels.astype(float)


def signal_labels(labels: pd.Series, dates) -> np.ndarray:
    """The label that sets each month's allocation: the label of the previous month, since a month's label is known
    only at its last trading day."""
    previous = pd.DatetimeIndex(dates) - pd.DateOffset(months=1)
    return labels.reindex(previous).to_numpy(dtype=float)


def strategy_c_deltas(signals, delta_max: float) -> np.ndarray:
    """The regime model's tilt: up by the band after a calm month, down after a stressed one."""
    signals = np.asarray(signals, dtype=float)
    deltas = np.where(signals == STRESSED, -delta_max, delta_max)
    return np.where(np.isnan(signals), 0.0, deltas)


def simulate_path(
    returns: pd.DataFrame,
    cibor_md,
    ages,
    deltas,
    glidepath: pd.DataFrame | None = None,
    contributions: pd.DataFrame | None = None,
    initial_value: float = 1.0,
    initial_weights: pd.Series | None = None,
    credit_first: bool | None = None,
    pal_rate: float | None = None,
) -> dict:
    """Run a strategy over one path of months: rebalance each month to the weights of the saver's age and tilt, and
    record the trading volume (half the sum of absolute weight changes) and the wealth after the PAL tax. Trading
    costs are charged afterwards on the recorded trading volume."""
    glidepath = data.load_model_glidepath() if glidepath is None else glidepath
    contributions = data.load_pensionsbidrag() if contributions is None else contributions
    cibor_md = np.asarray(cibor_md, dtype=float)
    ages = np.asarray(ages)
    deltas = np.asarray(deltas, dtype=float)
    if not len(returns) == len(cibor_md) == len(ages) == len(deltas):
        raise ValueError("returns, cibor_md, ages and deltas need one entry per month")
    credit_first = design_credit_first() if credit_first is None else credit_first
    risk = risk_tilt()

    prev_weights = glidepath.loc[ages[0]] if initial_weights is None else initial_weights
    monthly_returns = np.empty(len(returns))
    turnovers = np.empty(len(returns))
    achieved = np.empty(len(returns))
    weights_path = []
    paid_in = np.empty(len(returns))
    for i, (_, returns_row) in enumerate(returns.iterrows()):
        benchmark = glidepath.loc[ages[i]]
        achieved[i] = achievable_delta(benchmark, deltas[i], risk)
        weights = tilted_weights(benchmark, achieved[i], credit_first=credit_first, risk=risk)
        turnovers[i] = 0.5 * (weights - prev_weights).abs().sum()
        monthly_returns[i] = portfolio_month_return(weights, returns_row, cibor_md[i])
        paid_in[i] = contributions.loc[ages[i], "pension_pr_maaned"]
        weights_path.append(weights)
        prev_weights = weights
    taxed = pal_accumulate(monthly_returns, paid_in, initial_value, calendar_year_ends(returns.index), pal_rate)

    return {
        "monthly_returns": taxed["monthly"],
        "pretax_returns": monthly_returns,
        "tax": taxed["tax"],
        "turnover": turnovers,
        "deltas": deltas,
        "achieved_deltas": achieved,
        "weights": pd.DataFrame(weights_path, index=returns.index),
        "end_value": taxed["end_value"],
        "end_weights": prev_weights,
    }


def simulate_strategy_c(
    age: int,
    year: int,
    delta_max: float = 0.05,
    labels: pd.Series | None = None,
    labels_path: Path | str | None = None,
    returns: pd.DataFrame | None = None,
    rates: pd.DataFrame | None = None,
    glidepath: pd.DataFrame | None = None,
    contributions: pd.DataFrame | None = None,
    initial_value: float = 1.0,
    initial_weights: pd.Series | None = None,
) -> dict:
    returns = data.load_returns_hedged() if returns is None else returns
    rates = data.load_rates() if rates is None else rates
    labels = load_labels(labels_path) if labels is None else labels

    year_returns = returns.loc[returns.index.year == year]
    if len(year_returns) != 12:
        raise ValueError(f"expected 12 months of returns for {year}, got {len(year_returns)}")

    deltas = strategy_c_deltas(signal_labels(labels, year_returns.index), delta_max)
    result = simulate_path(
        year_returns,
        rates.loc[year_returns.index, "cibor_md"],
        np.full(len(year_returns), age),
        deltas,
        glidepath=glidepath,
        contributions=contributions,
        initial_value=initial_value,
        initial_weights=initial_weights,
        pal_rate=0.0,
    )
    return {
        "age": age,
        "year": year,
        "monthly_returns": list(result["monthly_returns"]),
        "turnover": list(result["turnover"]),
        "deltas": list(deltas),
        "annual_return": float(np.prod(1 + result["monthly_returns"]) - 1),
        "end_value": result["end_value"],
        "end_weights": result["end_weights"],
    }


TILT_DOWN, NO_TILT, TILT_UP, TILT_UP_GOVT_FIRST, TILT_DOWN_CASH, TILT_UP_THIRD, TILT_DOWN_THIRD = range(7)
TILT_UP_3_5, TILT_UP_1_5, TILT_DOWN_1_5, TILT_DOWN_3_5 = range(7, 11)


TILT_DOWN_THIRD_CASH = 11
TILT_DOWN_1_5_CASH, TILT_DOWN_3_5_CASH = 12, 13
STATE_SIGN = np.array([-1, 0, 1, 1, -1, 1 / 3, -1 / 3, 0.6, 0.2, -0.2, -0.6, -1 / 3, -0.2, -0.6])
CASH_STATES = (TILT_DOWN_CASH, TILT_DOWN_THIRD_CASH, TILT_DOWN_1_5_CASH, TILT_DOWN_3_5_CASH)
TO_CASH = {TILT_DOWN: TILT_DOWN_CASH, TILT_DOWN_THIRD: TILT_DOWN_THIRD_CASH, TILT_DOWN_1_5: TILT_DOWN_1_5_CASH,
           TILT_DOWN_3_5: TILT_DOWN_3_5_CASH}
N_STATES = len(STATE_SIGN)


DESTINATIONS = ("bonds", "cash", "bond_signal", "inflation_3pct", "inflation_rising")
SCALED_STATES = (TILT_UP, TILT_UP_THIRD, TILT_DOWN_THIRD, TILT_DOWN)

SCALED_STATES_FIFTHS = (TILT_UP, TILT_UP_3_5, TILT_UP_1_5, TILT_DOWN_1_5, TILT_DOWN_3_5, TILT_DOWN)


def tilt_states(deltas_at_unit_band) -> np.ndarray:
    return (np.asarray(deltas_at_unit_band, dtype=float) + NO_TILT).astype(int)


def share_levels(shares) -> tuple[np.ndarray, int]:
    shares = np.asarray(shares, dtype=float)
    filled = np.where(np.isnan(shares), 0.0, shares)
    for n in (3, 5):
        units = filled * n
        level = np.rint(units).astype(int)
        if not (np.abs(units - level) > 1e-9).any() and (level >= 0).all() and (level <= n).all():
            return level, n
    raise ValueError("scaled_states: stressed shares must be multiples of 1/3 or of 1/5 in [0, 1]")


def scaled_states(shares) -> np.ndarray:
    shares = np.asarray(shares, dtype=float)
    level, n = share_levels(shares)
    states = np.asarray(SCALED_STATES if n == 3 else SCALED_STATES_FIFTHS)
    return np.where(np.isnan(shares), NO_TILT, states[level])


def strategy_c_states(signals, destination: str = "bonds", bond_signals=None, inflation_signals=None,
                      scaled: bool = False) -> np.ndarray:
    """The regime model's tilt state per month (up after a calm month, down after a stressed one)."""
    if scaled:
        states = scaled_states(signals)
        if destination == "bonds":
            return states
    else:
        states = tilt_states(strategy_c_deltas(signals, 1.0))
    if destination == "bonds":
        return states
    def to_cash(where) -> np.ndarray:
        out = states
        for down, cash in TO_CASH.items():
            out = np.where((states == down) & where, cash, out)
        return out

    if destination == "cash":
        return to_cash(np.ones(states.shape, dtype=bool))
    if destination in ("inflation_3pct", "inflation_rising"):
        return to_cash(np.broadcast_to(np.asarray(inflation_signals, dtype=float) == 1, states.shape))
    if destination != "bond_signal":
        raise ValueError(f"unknown destination {destination!r}; known: {', '.join(DESTINATIONS)}")

    bond_stressed = np.broadcast_to(np.asarray(bond_signals, dtype=float) == STRESSED, states.shape)
    states = np.where((states == TILT_UP) & bond_stressed, TILT_UP_GOVT_FIRST, states)
    return to_cash(bond_stressed)


def state_weights(benchmark_weights: pd.Series, state: int, delta_max: float,
                  credit_first: bool = False, risk: str | None = None) -> tuple[pd.Series, float]:
    """The weights of one tilt state (up, none, down) at an age."""
    achieved = achievable_delta(benchmark_weights, STATE_SIGN[state] * delta_max, risk)
    if state in CASH_STATES:
        return cash_weights(benchmark_weights, achieved), achieved
    if risk is not None:
        return tilted_weights(benchmark_weights, achieved, risk=risk), achieved
    return tilted_weights(benchmark_weights, achieved, govt_first=state == TILT_UP_GOVT_FIRST,
                          credit_first=credit_first), achieved


def tilt_state_weights(glidepath: pd.DataFrame, ages, delta_max: float,
                       credit_first: bool | None = None) -> dict[str, np.ndarray]:
    """The target weights of every month of a path in every tilt state, so that a strategy only has to pick a state
    each month."""
    ages = np.asarray(ages)
    credit_first = design_credit_first() if credit_first is None else credit_first
    risk = risk_tilt()
    unique_ages = np.unique(ages)
    weights = np.empty((len(unique_ages), N_STATES, glidepath.shape[1]))
    achieved = np.empty((len(unique_ages), N_STATES))
    for i, age in enumerate(unique_ages):
        benchmark = glidepath.loc[age]
        for state in range(N_STATES):
            w, achieved[i, state] = state_weights(benchmark, state, delta_max, credit_first, risk)
            weights[i, state] = w.to_numpy()
    requested = STATE_SIGN * delta_max
    row = np.searchsorted(unique_ages, ages)
    return {
        "weights": weights[row],
        "achieved": achieved[row],
        "capped": (achieved != requested)[row],
    }


def simulate_paths(
    asset_returns: np.ndarray,
    indices: np.ndarray,
    target_weights: np.ndarray,
    states: np.ndarray,
    contributions,
    rebalance_every: int = 1,
    initial_value: float = 0.0,
    record: bool = False,
    tax_year_end=None,
    inflation=None,
) -> dict:
    """Run a strategy over many simulated paths at once, with contributions and the PAL tax, and record the trading
    volume each month. Trading costs are charged afterwards on the recorded trading volume."""
    n_paths, n_months = indices.shape
    contributions = np.asarray(contributions, dtype=float)
    monthly = np.empty((n_paths, n_months))
    turnover = np.zeros((n_paths, n_months))
    held_states = np.empty((n_paths, n_months), dtype=int)
    if record:
        weights_path = np.empty((n_paths, n_months, target_weights.shape[2]))
    previous_target = np.broadcast_to(target_weights[0, NO_TILT], (n_paths, target_weights.shape[2]))
    for m in range(n_months):
        if m % rebalance_every == 0:
            state = states[:, m]
            held = target_weights[m, state]
            turnover[:, m] = 0.5 * np.abs(held - previous_target).sum(axis=1)
            previous_target = held
        held_states[:, m] = state
        if record:
            weights_path[:, m] = held
        r = asset_returns[indices[:, m]]
        rp = (held * r).sum(axis=1)
        monthly[:, m] = rp
        if (m + 1) % rebalance_every != 0:
            held = held * (1 + r) / (1 + rp)[:, None]
    year_end = path_year_ends(n_months) if tax_year_end is None else np.asarray(tax_year_end, dtype=bool)
    level = price_levels(inflation, indices)
    taxed = pal_accumulate(monthly, contributions, initial_value, year_end, price_level=level)
    out = {"monthly_returns": taxed["monthly"], "pretax_returns": monthly, "turnover": turnover,
           "held_states": held_states, "end_value": taxed["end_value"], "tax_paid": taxed["tax_paid"],
           "pal_credit_unused": taxed["credit_unused"], "tax_year_end": year_end, "initial_value": initial_value,
           "price_level": level}
    if record:
        out["wealth"] = taxed["wealth"]
        out["tax"] = taxed["tax"]
        out["weights"] = weights_path
    return out


PRIVATE_EQUITY = "GDDUWI"
PRIVATE_BONDS = {model_variants.CURRENT_DESIGN: "SBWGU", model_variants.CARRY_DESIGN: "SBWGU", model_variants.PRE_DESIGN: "LEATTREU"}

PRIVATE_BOND_SERIES = {model_variants.CURRENT_DESIGN: ("sbwgu", "SBWGU_unhedged_dkk"),
                       model_variants.CARRY_DESIGN: ("sbwgu", "SBWGU_hedged"),
                       model_variants.PRE_DESIGN: ("unhedged", "LEATTREU")}
PRIVATE_CASH = "CASH_CIBOR"
PRIVATE_BAND = 1.0
E2_CATEGORIES = ("Globale aktier", "Emerging markets aktier", "Private equity")


E2_CATEGORIES_WITH_CREDIT = (*E2_CATEGORIES, "High-yield obligationer", "Emerging markets statsobligationer")


def private_equity_weight(benchmark: pd.DataFrame | None = None, categories=E2_CATEGORIES) -> pd.Series:
    benchmark = data.load_benchmark_glidepath() if benchmark is None else benchmark
    return benchmark[list(categories)].sum(axis=1).rename("E2")


def private_bond(name: str | None = None) -> str:
    return PRIVATE_BONDS[model_variants.design(name)]


def private_bond_returns(design: str | None = None, unhedged: pd.DataFrame | None = None) -> pd.Series:
    design = model_variants.design() if design is None else design
    source, column = PRIVATE_BOND_SERIES[design]
    if source == "sbwgu":
        series = data.load_sbwgu()[column]
    else:
        series = (data.load_returns_unhedged() if unhedged is None else unhedged)[column]
    return series.rename(PRIVATE_BONDS[design])


def private_columns(name: str | None = None) -> tuple[str, str]:
    return PRIVATE_EQUITY, private_bond(name)


def private_asset_returns(unhedged: pd.DataFrame | None = None, usd_dkk: pd.Series | None = None,
                          cibor_md: pd.Series | None = None, design: str | None = None) -> pd.DataFrame:
    unhedged = data.load_returns_unhedged() if unhedged is None else unhedged
    usd_dkk = data.load_rates()["usd_dkk"] if usd_dkk is None else usd_dkk
    fx = (usd_dkk / usd_dkk.shift(1)).reindex(unhedged.index)
    if fx.isna().any():
        raise ValueError("private_asset_returns: no previous month-end USD/DKK for every month")
    bonds = private_bond_returns(design, unhedged).reindex(unhedged.index)
    bond = bonds.name
    if bonds.isna().any():
        raise ValueError(f"private_asset_returns: {bond} missing for a month")
    out = pd.DataFrame({PRIVATE_EQUITY: (1 + unhedged[PRIVATE_EQUITY]) * fx - 1, bond: bonds},
                       index=unhedged.index)
    if cibor_md is None:
        return out[[PRIVATE_EQUITY, bond]]
    out[PRIVATE_CASH] = cibor_md.reindex(unhedged.index)
    if out[PRIVATE_CASH].isna().any():
        raise ValueError("private_asset_returns: cibor_md missing for a month")
    return out[[PRIVATE_EQUITY, bond, PRIVATE_CASH]]


def private_state_weights(e2: pd.Series, ages, band: float = PRIVATE_BAND, cash: bool = False,
                          thirds: bool = False) -> dict[str, np.ndarray]:
    ages = np.asarray(ages)
    base = e2.loc[ages].to_numpy(dtype=float)
    n = N_STATES if cash or thirds else 3
    requested = STATE_SIGN[:n] * band
    equity = np.clip(base[:, None] + requested[None, :], 0.0, 1.0)
    achieved = equity - base[:, None]
    if not cash:
        weights = np.stack([equity, 1 - equity], axis=2)
    else:
        rest = 1 - equity
        in_cash = np.isin(np.arange(n), CASH_STATES)
        weights = np.stack([equity, np.where(in_cash, 0.0, rest), np.where(in_cash, rest, 0.0)], axis=2)
    return {
        "weights": weights,
        "achieved": achieved,
        "capped": achieved != requested[None, :],
    }


if __name__ == "__main__":
    for age in (51, 66):
        result = simulate_strategy_a(age=age, year=2025)
        print(f"Age {age}, 2025: annual return {result['annual_return']:+.2%}")

    for age in (51, 66):
        result = simulate_strategy_b(age=age, year=2025)
        print(
            f"Age {age}, 2025 (Strategy B): annual return {result['annual_return']:+.2%}, "
            f"avg turnover {np.mean(result['turnover']):.4f}"
        )

    for age in (51, 66):
        result = simulate_strategy_c(age=age, year=2025)
        print(
            f"Age {age}, 2025 (Strategy C): annual return {result['annual_return']:+.2%}, "
            f"avg turnover {np.mean(result['turnover']):.4f}"
        )
