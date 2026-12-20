"""Real wage growth in Denmark from Statistics Denmark tables against the 1% assumption (tab:real_wages).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import build_data, simulate_strategies, model_variants

RAW = build_data.RAW_DIR / "dst"
FILES = {"ILON1": "dst_ilon1_earnings_industry_1974_1997.csv", "ILON6": "dst_ilon6_earnings_manufacturing_1980_2008.csv",
         "ILON2X": "dst_ilon2x_earnings_private_1994_2008.csv", "ILON12": "dst_ilon12_earnings_private_2005_2025.csv",
         "PRIS8": "dst_pris8_cpi_annual_1900_2025.csv", "NAHL2": "dst_nahl2_compensation_of_employees_1966_2025.csv",
         "NABB10": "dst_nabb10_employees_hours_1966_2025.csv"}

CHAIN = (("ILON1", 1975, 1980), ("ILON6", 1981, 1994), ("ILON2X", 1995, 2005), ("ILON12", 2006, 2025))
LAST = 2025
PERIODS = {"1990-2025": (1990, LAST), "2000-2025": (2000, LAST)}
CPI_TOLERANCE = 0.0015
OUT = model_variants.DIAGNOSTICS_ROOT / "real_wage_growth"


def read(table: str) -> pd.DataFrame:
    return pd.read_csv(RAW / FILES[table], sep=";", encoding="utf-8-sig")


def annual(frame: pd.DataFrame) -> pd.Series:
    tid = frame["TID"].astype(str)
    year = tid.str[:4].astype(int)
    out = frame.assign(year=year).groupby("year")["INDHOLD"].agg(["mean", "size"])
    full = 4 if tid.str.contains("Q").any() else 1
    return out.loc[out["size"] == full, "mean"].astype(float)


def earnings_index() -> tuple[pd.Series, dict[str, pd.Series]]:
    ilon1 = read("ILON1")
    ilon1 = ilon1.groupby("TID", as_index=False)["INDHOLD"].mean()
    sources = {"ILON1": annual(ilon1), "ILON6": annual(read("ILON6")), "ILON2X": annual(read("ILON2X")),
               "ILON12": annual(read("ILON12"))}
    growth = {}
    for name, first, last in CHAIN:
        s = sources[name]
        for y in range(first, last + 1):
            growth[y] = s.loc[y] / s.loc[y - 1] - 1
    level = [100.0]
    for y in range(CHAIN[0][1], LAST + 1):
        level.append(level[-1] * (1 + growth[y]))
    return pd.Series(level, index=range(CHAIN[0][1] - 1, LAST + 1), name="earnings_index"), sources


def cpi() -> pd.Series:
    t = read("PRIS8")
    return pd.Series(t["INDHOLD"].astype(float).to_numpy(), index=t["TID"].astype(int).to_numpy(), name="cpi")


def gate_cpi(annual_cpi: pd.Series) -> float:
    monthly = pd.read_csv(build_data.PROCESSED_DIR / "analysis_monthly_cpi_dk.csv", index_col="Date", parse_dates=True)
    years = monthly.groupby(monthly.index.year)["cpi_dk"].agg(["mean", "size"])
    mean = years.loc[years["size"] == 12, "mean"]
    mine = mean.pct_change().loc[2002:LAST]
    theirs = annual_cpi.pct_change().loc[mine.index]
    worst = float((mine - theirs).abs().max())
    if worst > CPI_TOLERANCE:
        raise AssertionError(f"gate: PRIS8's annual CPI changes differ from the stored monthly CPI by {worst:.4f}")
    return worst


def compensation() -> pd.DataFrame:
    d1 = read("NAHL2")
    emp = read("NABB10")
    per = lambda kind: emp[emp["SOCIO"].str.startswith(kind)].set_index("TID")["INDHOLD"].astype(float)
    out = pd.DataFrame({"compensation_dkk_m": d1.set_index("TID")["INDHOLD"].astype(float),
                        "employees": per("Employees"), "hours_k": per("Hours")})
    out.index = out.index.astype(int)
    out["per_employee"] = out["compensation_dkk_m"] * 1e6 / out["employees"]
    out["per_hour"] = out["compensation_dkk_m"] * 1e6 / (out["hours_k"] * 1e3)
    return out


def average_growth(level: pd.Series, first: int, last: int) -> float:
    return float((level.loc[last] / level.loc[first]) ** (1 / (last - first)) - 1)


def build() -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    index, sources = earnings_index()
    prices = cpi()
    comp = compensation()
    worst = gate_cpi(prices)
    overlap = sources["ILON2X"].loc[2005:2007].pct_change().dropna() - sources["ILON12"].loc[2005:2007].pct_change().dropna()
    series = {"earnings index (ILON chain)": index, "compensation per employee (national accounts)": comp["per_employee"],
              "compensation per hour worked (national accounts)": comp["per_hour"]}
    rows = []
    for name, nominal in series.items():
        real = nominal / prices.reindex(nominal.index)
        first = int(nominal.index.min())
        for period, (a, b) in {f"{first}-{LAST} (longest)": (first, LAST), **PERIODS}.items():
            rows.append({"series": name, "period": period, "first_year": a, "last_year": b, "years": b - a,
                         "nominal_growth": average_growth(nominal, a, b), "cpi_growth": average_growth(prices, a, b),
                         "real_growth": average_growth(real, a, b),
                         "real_growth_minus_assumption": average_growth(real, a, b) - simulate_strategies.WAGE_GROWTH,
                         "share_of_years_real_growth_above_1pct": float((real.loc[a:b].pct_change().dropna()
                                                                          > simulate_strategies.WAGE_GROWTH).mean())})
    years = pd.DataFrame({"cpi": prices.loc[1966:LAST], "earnings_index": index,
                          "compensation_per_employee": comp["per_employee"], "compensation_per_hour": comp["per_hour"]})
    for col in ("earnings_index", "compensation_per_employee", "compensation_per_hour"):
        years[f"{col}_real_growth"] = (years[col] / years["cpi"]).pct_change()
    years["cpi_growth"] = years["cpi"].pct_change()
    return pd.DataFrame(rows), years.rename_axis("year"), worst, float(overlap.abs().max())


def write(table: pd.DataFrame, name: str, notes: list[str], index: bool = False) -> None:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    path = OUT / "tables" / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        for note in notes:
            f.write(f"# {note}\n")
        table.to_csv(f, index=index, float_format="%.6f")
    print(path.relative_to(model_variants.ROOT).as_posix())


def main() -> None:
    summary, years, worst, overlap = build()
    source = ("Statistics Denmark, StatBank API (downloaded 2026-10-15; data/raw/dst/): earnings indices ILON1 (1975-80), "
              "ILON6 (1981-94, manufacturing), ILON2X (1995-2005, private sector), ILON12 (2006-25, corporations and "
              "organisations), chained by annual growth of the annual mean of the quarters; national accounts NAHL2 (D.1 "
              "compensation of employees, current prices) over NABB10 (employees; hours worked by employees); deflated by "
              "PRIS8 (CPI, annual average).")
    gates = (f"Gates: PRIS8's annual changes 2002-2025 equal those of data/processed/analysis_monthly_cpi_dk.csv (PRIS01, "
             f"PRIS113) within {worst * 100:.2f}pp (rounding); ILON2X and ILON12 annual growth in 2006-2007, where both "
             f"exist, differ by at most {overlap * 100:.2f}pp (ILON12 used from 2006).")
    write(summary, "real_wage_growth.csv", [
        "Average annual growth (geometric, from annual levels) over each period: nominal, CPI, real; real minus the "
        f"simulation's assumption of {simulate_strategies.WAGE_GROWTH:.0%} a year (run_experiment.WAGE_GROWTH); the share "
        "of years whose real growth exceeds 1%.", source, gates])
    write(years, "annual.csv", ["Annual levels and real growth rates.", source, gates], index=True)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.drop(columns=["first_year", "last_year"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(gates)


if __name__ == "__main__":
    main()
