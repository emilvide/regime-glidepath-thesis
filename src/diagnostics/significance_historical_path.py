"""Statistical tests on the historical path (Newey-West, Ledoit-Wolf, Reality Check). Not reported in the thesis.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import results_tables, bootstrap, ensembles, placebo_reorderings, portfolio, model_variants
from src import placebo_net_of_costs as pcb
from src.diagnostics import historical_path as hp

START_AGE = 41
TC = results_tables.NET_BP
OUT = model_variants.ROOT / "results" / "diagnostics" / "significance" / "tables"
TRIAL = model_variants.ROOT / "thesis" / "figures_test"
HEAD = "% (src/diagnostics/significance_historical_path.py): not referenced by the LaTeX files."
NAMES = {"A": "Benchmark", "B": "Momentum", "C": "Consensus", "D": "Volatility control"}
PAIRS = (("C", "A"), ("C", "B"), ("B", "A"), ("D", "A"))
SHARPE_PAIRS = (("C", "A"), ("C", "B"))
BLOCK = 5
BLOCK_CHECK = (2, 10)
DRAWS = 4999
SEED = 20261210
LABELS_DIR = model_variants.ROOT / "results/diagnostics/selection_pre2000/labels"
EXTRA = ("hmm_raw_returns_vol", "hmm_raw_macro_vol")
UNREGISTERED = {"hmm_raw_macro_vol": model_variants.ROOT / "results/variants/hmm_raw_macro_vol/labels/labels_monthly.csv"}
WEALTH_FILE = model_variants.ROOT / "results/diagnostics/path_summary/tables/band_5pp.csv"


def c_states(name: str) -> np.ndarray:
    pcb.use_signal_variant()
    if name in UNREGISTERED:
        labels = portfolio.load_labels(UNREGISTERED[name])
    else:
        model_variants.use(name)
        if name == "consensus_2":
            labels = ensembles.threshold_labels(name)["label"].astype(float)
        else:
            labels = portfolio.load_labels()
    ctx = placebo_reorderings.historical_context()
    series = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], labels, **portfolio.rule_inputs())
    states = placebo_reorderings.signal_states("C", series[placebo_reorderings.SIGNAL_KEY["C"]], destination=model_variants.destination(),
                                   bond_signals=series.get("signal_bond"), series=series)
    pcb.use_signal_variant()
    return states


def candidates() -> list[str]:
    cols = pd.read_csv(LABELS_DIR / "walk_forward_labels_1990.csv", comment="#", nrows=1).columns[1:]
    names = [*cols, *EXTRA]
    if len(names) != 20:
        raise AssertionError(f"expected 20 candidates, got {len(names)}")
    return names


def nw_lags(t: int) -> int:
    return int(np.floor(4 * (t / 100) ** (2 / 9)))


def newey_west(d: np.ndarray, lags: int) -> tuple[float, float]:
    t, u = len(d), d - d.mean()
    s = u @ u / t
    for j in range(1, lags + 1):
        s += 2 * (1 - j / (lags + 1)) * (u[j:] @ u[:-j]) / t
    return d.mean(), np.sqrt(s / t)


def sharpe_diff(r1: np.ndarray, r2: np.ndarray) -> float:
    return r1.mean() / r1.std() - r2.mean() / r2.std()


def gradient(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    m1, m2, g1, g2 = r1.mean(), r2.mean(), (r1 ** 2).mean(), (r2 ** 2).mean()
    v1, v2 = g1 - m1 ** 2, g2 - m2 ** 2
    return np.array([g1 / v1 ** 1.5, -g2 / v2 ** 1.5, -0.5 * m1 / v1 ** 1.5, 0.5 * m2 / v2 ** 1.5])


def y_matrix(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    return np.column_stack([r1, r2, r1 ** 2, r2 ** 2])


def psi_parzen_pw(y: np.ndarray) -> np.ndarray:
    v = y - y.mean(axis=0)
    x, z = v[:-1], v[1:]
    a = np.linalg.lstsq(x, z, rcond=None)[0].T
    e = z - x @ a.T
    t, n = e.shape
    rho = np.array([np.sum(e[1:, i] * e[:-1, i]) / np.sum(e[:-1, i] ** 2) for i in range(n)])
    sig = np.array([np.mean((e[1:, i] - rho[i] * e[:-1, i]) ** 2) for i in range(n)])
    num = np.sum(4 * rho ** 2 * sig ** 2 / (1 - rho) ** 8)
    den = np.sum(sig ** 2 / (1 - rho) ** 4)
    bw = 2.6614 * (num / den * t) ** 0.2
    psi = e.T @ e / t
    for j in range(1, t):
        q = j / bw
        if q > 1:
            break
        w = 1 - 6 * q ** 2 + 6 * q ** 3 if q <= 0.5 else 2 * (1 - q) ** 3
        g = e[j:].T @ e[:-j] / t
        psi += w * (g + g.T)
    inv = np.linalg.inv(np.eye(n) - a)
    return inv @ psi @ inv.T


def psi_blocks(y: np.ndarray, b: int) -> np.ndarray:
    l = len(y) // b
    zeta = np.sqrt(b) * (y[:l * b] - y[:l * b].mean(axis=0)).reshape(l, b, -1).mean(axis=1)
    return zeta.T @ zeta / l


def ledoit_wolf(r1: np.ndarray, r2: np.ndarray, b: int, draws: int, rng) -> dict:
    t = len(r1)
    diff = sharpe_diff(r1, r2)
    grad = gradient(r1, r2)
    se = np.sqrt(grad @ psi_parzen_pw(y_matrix(r1, r2)) @ grad / t)
    l = t // b
    tb = l * b
    count = 0
    for _ in range(draws):
        starts = rng.integers(0, t, l)
        idx = ((starts[:, None] + np.arange(b)[None, :]) % t).ravel()
        s1, s2 = r1[idx], r2[idx]
        g = gradient(s1, s2)
        se_b = np.sqrt(g @ psi_blocks(y_matrix(s1, s2), b) @ g / tb)
        if abs(sharpe_diff(s1, s2) - diff) / se_b >= abs(diff) / se:
            count += 1
    return {"sharpe_diff_monthly": diff, "se_hac": se, "p_value": (count + 1) / (draws + 1)}


def stationary_indices(t: int, mean_block: float, draws: int, rng) -> np.ndarray:
    idx = np.empty((draws, t), dtype=int)
    idx[:, 0] = rng.integers(0, t, draws)
    new = rng.random((draws, t)) < 1 / mean_block
    fresh = rng.integers(0, t, (draws, t))
    for i in range(1, t):
        idx[:, i] = np.where(new[:, i], fresh[:, i], (idx[:, i - 1] + 1) % t)
    return idx


def reality_check(d: np.ndarray, idx: np.ndarray) -> dict:
    t, _ = d.shape
    mean = d.mean(axis=0)
    boot = np.stack([d[row].mean(axis=0) for row in idx])
    centred = boot - mean
    v_rc = np.sqrt(t) * mean.max()
    p_rc = np.mean(np.sqrt(t) * centred.max(axis=1) >= v_rc)
    omega = np.sqrt(t) * centred.std(axis=0)
    t_spa = max((np.sqrt(t) * mean / omega).max(), 0.0)
    thresh = -np.sqrt(omega ** 2 / t * 2 * np.log(np.log(t)))
    out = {}
    for kind, mu in (("consistent", np.where(mean >= thresh, mean, 0.0)), ("lower", np.maximum(mean, 0.0)),
                     ("upper", mean)):
        z = np.sqrt(t) * (centred + mean - mu) / omega
        out[f"spa_p_{kind}"] = np.mean(np.maximum(z.max(axis=1), 0.0) >= t_spa)
    return {"rc_statistic": v_rc, "rc_p_value": p_rc, "spa_statistic": t_spa, **out}


def preview(df: pd.DataFrame, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 0.45 * (len(df) + 2)))
    ax.axis("off")
    tab = ax.table(cellText=df.astype(str).values, colLabels=list(df.columns), loc="center", cellLoc="right")
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.auto_set_column_width(list(range(len(df.columns))))
    ax.set_title(title, fontsize=9, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def signed(x: float, d: int) -> str:
    r = round(x, d)
    return rf"\num{{{0:.{d}f}}}" if r == 0 else rf"\num{{{r:+.{d}f}}}"


def significance_table(nw: pd.DataFrame, lw: pd.DataFrame, t: int, lags: int) -> None:
    main = lw[lw["block_length"] == BLOCK]
    rows, tex = [], []
    for _, r in nw.iterrows():
        pair = r["comparison"]
        hit = main[main["comparison"] == pair]
        row = {"comparison": r["label"], "mean difference pp a year": round(r["mean_diff_pp_year"], 2),
               "t-statistic": round(r["t_stat"], 2), "p-value": round(r["p_value"], 3)}
        cells = [signed(r["mean_diff_pp_year"], 2), rf"\num{{{r['t_stat']:.2f}}}", rf"\num{{{r['p_value']:.3f}}}"]
        if len(hit):
            h = hit.iloc[0]
            row.update({"Sharpe difference": round(h["sharpe_diff_annual"], 3), "Sharpe p-value": round(h["p_value"], 3)})
            cells += [signed(h["sharpe_diff_annual"], 3), rf"\num{{{h['p_value']:.3f}}}"]
        else:
            row.update({"Sharpe difference": "", "Sharpe p-value": ""})
            cells += ["", ""]
        rows.append(row)
        tex.append(f"    {r['label'].replace(' - ', ' $-$ ')} & " + " & ".join(cells) + r" \\")
    df = pd.DataFrame(rows)
    df.to_csv(TRIAL / "tab_6_significance_trial.csv", index=False)
    stacked = r"\sphead{\begin{tabular}[b]{@{}r@{}}%s\\%s\end{tabular}}"
    heads = [stacked % ("Mean difference,", "pp a year"), r"\sphead{$t$-statistic}", r"\sphead{$p$-value}",
             stacked % ("Sharpe ratio", "difference"), r"\sphead{$p$-value}"]
    lines = [HEAD, r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Tests of the differences in mean monthly return and Sharpe ratio on the historical path, "
             r"2000--2026, out of sample}",
             r"  \label{tab:significance}", r"  \small", r"  \sptablestyle", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrr@{}}", r"    \sptoprule",
             r"    & \multicolumn{3}{c}{\sphead{Mean monthly return}} & \multicolumn{2}{c}{\sphead{Sharpe ratio}} \\",
             r"    \cmidrule(lr){2-4} \cmidrule(l){5-6}",
             "    & " + " & ".join(heads) + r" \\", r"    \spmidrule", *tex, r"    \bottomrule", r"  \end{tabularx}",
             rf"  \exhibitnote{{Note: {t:,} monthly returns of a saver aged 41 in October 2000, after PAL tax and "
             r"net of 10 basis points of trading costs, $\pm5$pp band. Mean monthly return: mean difference times "
             rf"12, with a Newey--West $t$-statistic ({lags} lags). Sharpe ratio: annualised, of returns in excess "
             r"of one-month CIBOR, with the $p$-value of the Ledoit and Wolf (2008) "
             rf"studentized circular block bootstrap (block length {BLOCK}, {DRAWS:,} draws). Two-sided $p$-values. "
             r"Source: our calculations.}", r"\end{table}", ""]
    (TRIAL / "tab_6_significance_trial.tex").write_text("\n".join(lines), encoding="utf-8")
    preview(df, TRIAL / "tab_6_significance_trial.png", "Trial: significance tests on the historical path")


def wealth_table(w: pd.DataFrame) -> None:
    cols = (("mean", "Mean"), ("p5", "5th percentile"), ("median", "Median"), ("p95", "95th percentile"),
            ("skewness", "Skewness"))
    df = w[["name", *[c for c, _ in cols]]].rename(columns={"name": "strategy", **dict(cols)})
    df.round(3).to_csv(TRIAL / "tab_6_wealth_distribution_trial.csv", index=False)
    tex = [f"    {r['name']} & " + " & ".join(rf"\num{{{r[c]:.2f}}}" for c, _ in cols) + r" \\"
           for _, r in w.iterrows()]
    stacked = r"\sphead{\begin{tabular}[b]{@{}r@{}}%s\\%s\end{tabular}}"
    heads = [r"\sphead{Mean}", stacked % ("5th", "percentile"), r"\sphead{Median}", stacked % ("95th", "percentile"),
             r"\sphead{Skewness}"]
    lines = [HEAD, r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Distribution of wealth at 67, 5,000 simulated paths from 2000--2026 returns}",
             r"  \label{tab:wealth_distribution}", r"  \small", r"  \sptablestyle", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrr@{}}", r"    \sptoprule",
             "    & " + " & ".join(heads) + r" \\", r"    \spmidrule", *tex, r"    \bottomrule", r"  \end{tabularx}",
             r"  \exhibitnote{Note: Wealth at 67 in million 2024 DKK, after PAL tax and net of 10 basis points of "
             r"trading costs, $\pm5$pp band; skewness has no unit. Source: our calculations.}",
             r"\end{table}", ""]
    (TRIAL / "tab_6_wealth_distribution_trial.tex").write_text("\n".join(lines), encoding="utf-8")
    preview(df.round(2), TRIAL / "tab_6_wealth_distribution_trial.png", "Trial: distribution of wealth at 67")


def main() -> None:
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    real, _ = pcb.signals()
    pcb.use_signal_variant()
    ctx = hp.context(START_AGE)
    dates = ctx["hedged"].index
    t = len(dates)
    if ctx["ages"].max() >= 67:
        raise AssertionError("the window reaches 67")
    names = candidates()
    cand_states = {n: c_states(n) for n in names}
    if not np.array_equal(cand_states["consensus_5"], real["C"]):
        raise AssertionError("gate: consensus_5's candidate states differ from placebo_current_base's real C")
    for n in ("jump_lambda20", "hmm_raw_returns_vol"):
        pcb.use_signal_variant()
        series = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], portfolio.load_labels(
            model_variants.labels_path(n)), **portfolio.rule_inputs())
        if not np.array_equal(placebo_reorderings.signal_states("C", series["signal_c"], series=series), cand_states[n]):
            raise AssertionError(f"gate: {n} under Consensus's rule differs from its own variant's")
    pcb.use_signal_variant()
    strat = np.vstack([real[s] for s in "ABCD"])
    monthly = dict(zip("ABCD", hp.run(ctx, strat, TC)))
    cand = dict(zip(names, hp.run(ctx, np.vstack([cand_states[n] for n in names]), TC)))
    if not np.allclose(cand["consensus_5"], monthly["C"], rtol=0, atol=1e-14):
        raise AssertionError("gate: consensus_5 as a candidate differs from C")
    cibor = ctx["cibor_paths"][0]
    print(f"series: {t} months, {dates[0]:%Y-%m} to {dates[-1]:%Y-%m}; {time.perf_counter() - start:.0f} s", flush=True)


    lags = nw_lags(t)
    nw = []
    for x, y in PAIRS:
        mean, se = newey_west(monthly[x] - monthly[y], lags)
        tt = mean / se
        nw.append({"comparison": f"{x} - {y}", "label": f"{NAMES[x]} - {NAMES[y]}","months": t, "lags": lags,
                   "mean_diff_monthly": mean, "mean_diff_pp_year": 1200 * mean, "se_nw_monthly": se,
                   "t_stat": tt, "p_value": 2 * stats.norm.sf(abs(tt))})
    nw = pd.DataFrame(nw)


    lw = []
    excess = {s: monthly[s] - cibor for s in "ABC"}
    for b in (BLOCK, *BLOCK_CHECK):
        for x, y in SHARPE_PAIRS:
            res = ledoit_wolf(excess[x], excess[y], b, DRAWS, np.random.default_rng(SEED + b))
            lw.append({"comparison": f"{x} - {y}", "months": t, "block_length": b, "draws": DRAWS,
                       "sharpe_x_annual": np.sqrt(12) * excess[x].mean() / excess[x].std(),
                       "sharpe_y_annual": np.sqrt(12) * excess[y].mean() / excess[y].std(),
                       "sharpe_diff_annual": np.sqrt(12) * res["sharpe_diff_monthly"],
                       "se_hac_annual": np.sqrt(12) * res["se_hac"], "p_value": res["p_value"]})
    lw = pd.DataFrame(lw)
    print(f"Ledoit-Wolf done; {time.perf_counter() - start:.0f} s", flush=True)


    d = np.column_stack([cand[n] - monthly["A"] for n in names])
    idx = stationary_indices(t, BLOCK, DRAWS, rng)
    rc = reality_check(d, idx)
    means = pd.Series(d.mean(axis=0) * 1200, index=names).sort_values(ascending=False)
    rank = int(np.flatnonzero(means.index == "consensus_5")[0]) + 1
    rc_row = pd.DataFrame([{"months": t, "candidates": len(names), "mean_block_length": BLOCK, "draws": DRAWS,
                            "best_candidate": means.index[0], "best_mean_diff_pp_year": means.iloc[0],
                            "consensus_rank": rank, "consensus_mean_diff_pp_year": means["consensus_5"], **rc}])
    cand_table = pd.DataFrame({"candidate": means.index, "rank": np.arange(1, len(names) + 1),
                               "mean_diff_pp_year": means.to_numpy(),
                               "t_stat_nw": [newey_west(cand[n] - monthly["A"], lags)[0]
                                             / newey_west(cand[n] - monthly["A"], lags)[1] for n in means.index]})


    wealth = pd.read_csv(WEALTH_FILE, comment="#")
    if len(wealth) != 5000:
        raise AssertionError(f"{WEALTH_FILE}: {len(wealth)} paths")
    wd = pd.DataFrame([{"strategy": s, "name": NAMES[s], "paths": len(wealth),
                        "mean": wealth[f"{s}_wealth_m"].mean(), "p5": wealth[f"{s}_wealth_m"].quantile(0.05),
                        "median": wealth[f"{s}_wealth_m"].median(), "p95": wealth[f"{s}_wealth_m"].quantile(0.95),
                        "skewness": stats.skew(wealth[f"{s}_wealth_m"], bias=False)} for s in "ABCD"])

    OUT.mkdir(parents=True, exist_ok=True)
    common = (f"(src/diagnostics/significance_historical_path.py): the historical path of fig:historical_path, a "
              f"saver aged 41 in 2000-10 (67 in 2026-10), DKK 1, no contributions, 5pp band, monthly rebalancing, "
              f"base parameters, after the PAL tax, net of 10bp; {t} monthly returns, {dates[0]:%Y-%m} to "
              f"{dates[-1]:%Y-%m}. A benchmark, B momentum, C Consensus (consensus_5), D volatility control.")
    results_tables.write_table(nw, OUT / "newey_west.csv", [
        common, f"Newey-West t-test of the mean monthly return difference: Bartlett kernel, lags = floor(4 (T/100)^"
        f"(2/9)) = {lags}; mean_diff_pp_year = 1200 x the monthly mean; two-sided p-value, normal distribution."])
    results_tables.write_table(lw, OUT / "sharpe_lw.csv", [
        common, "Ledoit and Wolf (2008) test of the Sharpe ratio difference, excess over one-month CIBOR (cibor_md): "
        "studentized circular block bootstrap, original standard error prewhitened Parzen-kernel HAC, bootstrap "
        f"standard errors from block means; two-sided p = (#{{d* >= d}} + 1) / (draws + 1), seed {SEED} + block "
        f"length. Block length {BLOCK} is the reported one; {BLOCK_CHECK} as a check. Sharpe ratios annualised "
        "(x sqrt 12), population standard deviation."])
    results_tables.write_table(rc_row, OUT / "reality_check.csv", [
        common, f"White (2000) Reality Check and Hansen (2005) SPA: H0 no candidate, run as Strategy C, has a "
        f"higher mean monthly return than A. {len(names)} candidates (the 18 signals of results/diagnostics/"
        "selection_pre2000/labels plus hmm_raw_returns_vol and hmm_raw_macro_vol, with their stored labels over "
        "2000-2026). Stationary bootstrap, mean block length "
        f"{BLOCK}, {DRAWS} draws, seed {SEED}. rc_p_value: White's p-value; spa_p_consistent: Hansen's SPA_c (lower, "
        "upper: SPA_l, SPA_u). consensus_rank: Consensus's rank by mean difference (1 the highest)."])
    results_tables.write_table(cand_table, OUT / "reality_check_candidates.csv", [
        common, "Each candidate run as Strategy C minus A: mean monthly return difference x 1200 (pp a year), "
        f"Newey-West t-statistic ({lags} lags); ranked by the mean difference."])
    results_tables.write_table(wd, OUT / "wealth_distribution.csv", [
        "(src/diagnostics/significance_historical_path.py): wealth at 67 (m 2024 DKK, after PAL tax, net of 10bp, "
        "5pp band) on the 5,000 simulated paths from 2000-2026 returns, from results/diagnostics/path_summary/"
        "tables/band_5pp.csv. Percentiles: linear interpolation; skewness: adjusted Fisher-Pearson (bias=False)."])
    results_tables.write_table(pd.DataFrame({"month": dates.strftime("%Y-%m"), "cibor_md": cibor,
                                       **{s: monthly[s] for s in "ABCD"}}), OUT / "returns.csv", [
        common, "Monthly after-tax returns behind the tests (decimal), cibor_md: one-month CIBOR, monthly."])

    TRIAL.mkdir(parents=True, exist_ok=True)
    significance_table(nw, lw, t, lags)
    wealth_table(wd)
    print(nw.round(4).to_string(index=False))
    print(lw.round(4).to_string(index=False))
    print(rc_row.T.to_string())
    print(cand_table.round(3).to_string(index=False))
    print(wd.round(3).to_string(index=False))
    print(f"done in {time.perf_counter() - start:.0f} s")


BAND_PAIRS = (("C", "B"), ("C", "A"))


def run_band(ctx: dict, states: np.ndarray, tc_bp: float, delta_max: float) -> np.ndarray:
    from src import simulate_strategies
    from src.simulate_strategies import BASE, REBALANCING
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    weights = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta_max)["weights"]
    idx = ctx["indices"]
    sim = portfolio.simulate_paths(hist, np.tile(idx, (len(states), 1)), weights, states[:, idx[0]],
                                   ctx["contributions"], rebalance_every=REBALANCING[BASE["rebal_freq"]],
                                   **portfolio.tax_inputs(ctx))
    turnover = sim["turnover"]
    drag = turnover.sum(axis=1) / (turnover.shape[1] / 12) * tc_bp / 1e4 / 12
    taxed = portfolio.pal_accumulate(sim["pretax_returns"] - drag[:, None], ctx["contributions"],
                                     sim["initial_value"], sim["tax_year_end"], price_level=sim["price_level"])
    return taxed["monthly"]


def band_tests() -> None:
    from src.diagnostics.wide_bands import MAX_BAND
    real, _ = pcb.signals()
    pcb.use_signal_variant()
    ctx = hp.context(START_AGE)
    dates = ctx["hedged"].index
    t = len(dates)
    lags = nw_lags(t)
    stacked = np.vstack([real[s] for s in "ABC"])
    base = hp.run(ctx, stacked, TC)
    if not np.allclose(run_band(ctx, stacked, TC, 0.05), base, rtol=0, atol=1e-14):
        raise AssertionError("gate: run_band at 5pp differs from historical_path_age42.run")
    stored = results_tables.read_table(OUT / "newey_west.csv").set_index("comparison")
    rows = []
    for label, band in (("5pp", 0.05), ("20pp", 0.20), ("max", MAX_BAND)):
        monthly = dict(zip("ABC", base if band == 0.05 else run_band(ctx, stacked, TC, band)))
        for x, y in BAND_PAIRS:
            mean, se = newey_west(monthly[x] - monthly[y], lags)
            tt = mean / se
            row = {"comparison": f"{x} - {y}", "band": label, "delta_max": band, "months": t, "lags": lags,
                   "mean_diff_pp_year": 1200 * mean, "t_stat": tt, "p_value": 2 * stats.norm.sf(abs(tt))}
            if band == 0.05:
                s = stored.loc[f"{x} - {y}"]
                if not np.isclose(s["t_stat"], tt, rtol=1e-8) or int(s["months"]) != t:
                    raise AssertionError(f"gate: {x} - {y} at 5pp differs from the stored newey_west.csv")
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["comparison", "delta_max"], ascending=[False, True])
    results_tables.write_table(table, OUT / "band_tests.csv", [
        f"(src/diagnostics/significance_historical_path.py, command bands): Newey-West t-tests of the mean monthly "
        f"return difference, C - B and C - A, on the historical path of fig:historical_path (a saver aged 41 in "
        f"2000-10, DKK 1, no contributions, base parameters, after the PAL tax, net of 10bp), {t} months "
        f"{dates[0]:%Y-%m} to {dates[-1]:%Y-%m}, at the tilt bands 5pp (the stored newey_west.csv, reproduced), "
        f"20pp and the widest feasible band (max, delta_max {MAX_BAND:.4f}: band_extension.MAX_BAND, as in the band "
        "sweep). A has no band. Bartlett kernel, lags = floor(4 (T/100)^(2/9)) = "
        f"{lags}; mean_diff_pp_year = 1200 x the monthly mean; two-sided p-value, normal distribution."])
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    import sys

    band_tests() if sys.argv[1:] == ["bands"] else main()
