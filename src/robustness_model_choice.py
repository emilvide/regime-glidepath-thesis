"""The other regime models tilting the glide path, against the benchmark and momentum (tab:models_pension).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import model_variants

ROOT = model_variants.ROOT
TRIAL = ROOT / "thesis" / "figures_test"
HEAD = "% (src/robustness_model_choice.py): not referenced by the LaTeX files."

PLACEBO_FILE = ROOT / "results/robustness/placebo_20261208/placebo/placebo.csv"
PLACEBO_ROWS = (("C", "Consensus"), ("B", "Momentum"), ("D", "Volatility control"))
PLACEBO_TC, PLACEBO_PATHS = 10, 5000

PLACEBO_COLS = (("bootstrap", "terminal_wealth", "Wealth at 67"), ("bootstrap", "max_drawdown", "Maximum drawdown"),
                ("bootstrap", "worst_12m_drawdown_final20y", "Worst 12m drawdown"),
                ("historical67", "wealth_at_67", "Wealth at 67"), ("historical", "max_drawdown", "Maximum drawdown"),
                ("historical", "worst_12m_drawdown", "Worst 12m drawdown"))

MODEL_ROWS = (
    ("Consensus (base)", "results/variants/consensus_5"),
    ("Consensus, training from 1963", "results/sensitivity/training_1963_current_design/consensus_5"),
    ("Consensus, training from 1937", "results/sensitivity/training_1937/consensus_5"),
    (r"Consensus ($\lambda$ 5, 20, 50)", "results/variants/consensus_3"),
    ("Scaled ensemble", "results/variants/scaled_ensemble"),
    *((rf"Jump model, $\lambda = {lam}$", f"results/variants/jump_lambda{lam}") for lam in (5, 10, 20, 35, 50)),
    (r"Macro jump model, $\lambda = 20$", "results/variants/jump_macro_lambda20"),
    ("Classic HMM, raw returns", "results/variants/hmm_raw_returns_vol"),
)
METRICS = (("terminal_wealth", 1e-6, 2), ("max_drawdown", 100, 1), ("worst_12m_drawdown_final20y", 100, 1))


def signed(x: float, d: int) -> str:
    r = round(x, d)
    return rf"\num{{{0:.{d}f}}}" if r == 0 else rf"\num{{{r:+.{d}f}}}"


def preview(df: pd.DataFrame, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 0.45 * (len(df) + 2)))
    ax.axis("off")
    t = ax.table(cellText=df.astype(str).values, colLabels=list(df.columns), loc="center", cellLoc="right")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.auto_set_column_width(list(range(len(df.columns))))
    ax.set_title(title, fontsize=9, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def placebo_table() -> None:
    rows, tex = [], []
    table = pd.read_csv(PLACEBO_FILE, comment="#")
    table = table[(table["tc_bp"] == PLACEBO_TC) & table["n_paths"].isin([1, PLACEBO_PATHS])]
    for code, name in PLACEBO_ROWS:
        p = table[table["strategy"] == code]
        row = {"strategy": name, "source": PLACEBO_FILE.relative_to(ROOT).as_posix()}
        cells = []
        for version, metric, label in PLACEBO_COLS:
            key = f"{'simulated' if version == 'bootstrap' else 'historical'}: {label}"
            hit = p[(p["version"] == version) & (p["metric"] == metric)]
            if len(hit) != 1 or int(hit["n_placebo"].iloc[0]) != 1000:
                raise ValueError(f"{PLACEBO_FILE}: {code} {version} {metric} not found once with 1,000 placebos")
            rank = float(hit["percentile_rank"].iloc[0])
            row[key] = rank
            row[f"{key}: real"], row[f"{key}: placebo mean"] = float(hit["real"].iloc[0]), float(
                hit["placebo_mean"].iloc[0])
            cells.append(rf"\num{{{rank:.1f}}}")
        rows.append(row)
        tex.append(f"    {name} & " + " & ".join(cells) + r" \\")
    df = pd.DataFrame(rows)
    TRIAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRIAL / "tab_6_placebo_trial.csv", index=False)
    stacked = r"\sphead{\begin{tabular}[b]{@{}r@{}}%s\\%s\end{tabular}}"
    heads = [stacked % ("Wealth", "at 67"), stacked % ("Maximum", "drawdown"), stacked % ("Worst 12m", "drawdown"),
             stacked % ("Wealth", "at 67"), stacked % ("Maximum", "drawdown"), stacked % ("Worst 12m", "drawdown")]
    lines = [HEAD, r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Percentile rank of each strategy among placebo timings, 5,000 simulated paths from "
             r"2000--2026 returns, and the historical path, 2000--2026, out of sample}",
             r"  \label{tab:placebo}", r"  \small", r"  \sptablestyle", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrrr@{}}", r"    \sptoprule",
             r"    & \multicolumn{3}{c}{\sphead{Simulated paths}} & \multicolumn{3}{c}{\sphead{Historical path}} \\",
             r"    \cmidrule(lr){2-4} \cmidrule(l){5-7}",
             "    & " + " & ".join(heads) + r" \\", r"    \spmidrule", *tex, r"    \bottomrule", r"  \end{tabularx}",
             r"  \exhibitnote{Note: Share of 1,000 placebo timings that do worse than the strategy's own signal, ties "
             r"counted half, \%; a placebo keeps the strategy's calm and stressed spells but reorders them at random. "
             r"Simulated paths: mean over the paths; worst 12m drawdown: in the final 20 years. Historical path: DKK 1 "
             r"invested at 50 in October 2000; wealth at 67: its value in September 2017; drawdowns: over the whole "
             r"period. $\pm5$pp band, after PAL tax and net of 10 basis points of trading costs. "
             r"Source: our calculations.}",
             r"\end{table}", ""]
    (TRIAL / "tab_6_placebo_trial.tex").write_text("\n".join(lines), encoding="utf-8")
    shown = df[["strategy"] + [f"{'simulated' if v == 'bootstrap' else 'historical'}: {lab}"
                               for v, _, lab in PLACEBO_COLS]]
    preview(shown, TRIAL / "tab_6_placebo_trial.png", "Trial: percentile rank among 1,000 placebo timings")


def model_table() -> list[str]:
    rows, tex, missing = [], [], []
    for name, folder in MODEL_ROWS:
        path = ROOT / folder / "tables" / "paired_all.csv"
        if not path.exists():
            missing.append(f"{name} ({folder})")
            continue
        p = pd.read_csv(path, comment="#")
        p = p[p["tc_bp"] == 10]
        row, cells = {"signal": name, "source": path.relative_to(ROOT).as_posix()}, []
        for comp, short in (("C - A", "benchmark"), ("C - B", "momentum")):
            for metric, scale, d in METRICS:
                hit = p[(p["comparison"] == comp) & (p["metric"] == metric)]
                if len(hit) != 1 or int(hit["n_paths"].iloc[0]) != 5000:
                    raise ValueError(f"{path}: {comp} {metric} not found once on 5,000 paths")
                mean, share = float(hit["mean"].iloc[0]) * scale, 100 * float(hit["share_above_zero"].iloc[0])
                row[f"against {short}: {metric} mean"] = mean
                row[f"against {short}: {metric} share better %"] = share
                cells.append(f"{signed(mean, d)} ({share:.0f})")
        rows.append(row)
        tex.append(f"    {name} & " + " & ".join(cells) + r" \\")
    df = pd.DataFrame(rows)
    df.to_csv(TRIAL / "tab_6_robust_model_trial.csv", index=False, float_format="%.6f")
    stacked = r"\sphead{\begin{tabular}[b]{@{}r@{}}%s\\%s\end{tabular}}"
    heads = [stacked % ("Wealth", "at 67"), stacked % ("Maximum", "drawdown"), stacked % ("Worst 12m", "drawdown")] * 2
    lines = [HEAD, r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Robustness to the choice of regime model and training start, 5,000 simulated paths from "
             r"2000--2026 returns}",
             r"  \label{tab:robust_model}", r"  \small", r"  \sptablestyle", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrrr@{}}", r"    \sptoprule",
             r"    & \multicolumn{3}{c}{\sphead{Against Benchmark}} & \multicolumn{3}{c}{\sphead{Against Momentum}} \\",
             r"    \cmidrule(lr){2-4} \cmidrule(l){5-7}",
             "    & " + " & ".join(heads) + r" \\", r"    \spmidrule", *tex, r"    \bottomrule", r"  \end{tabularx}",
             r"  \exhibitnote{Note: The tilt with the row's signal minus the strategy in the panel, mean over the "
             r"paths, with the share of paths on which the tilt does better in brackets, \%. Wealth in million 2024 "
             r"DKK; drawdowns in pp, positive when the tilt's is smaller; worst 12m drawdown: in the final 20 years. "
             r"Classic HMM: two-state Gaussian HMM on the daily excess return, the more volatile state stressed. "
             r"$\pm5$pp band, after PAL tax and net of 10 basis points of trading costs. Source: our calculations.}",
             r"\end{table}", ""]
    (TRIAL / "tab_6_robust_model_trial.tex").write_text("\n".join(lines), encoding="utf-8")
    shown = df[["signal"]].copy()
    for short in ("benchmark", "momentum"):
        for metric, _, d in METRICS:
            shown[f"vs {short}: {metric}"] = [f"{m:+.{d}f} ({s:.0f})" for m, s in
                                             zip(df[f"against {short}: {metric} mean"],
                                                 df[f"against {short}: {metric} share better %"])]
    shown["signal"] = shown["signal"].str.replace(r"$\lambda$", "lambda", regex=False).str.replace(
        r"$\lambda = ", "lambda = ", regex=False).str.replace("$", "", regex=False)
    preview(shown, TRIAL / "tab_6_robust_model_trial.png", "Trial: robustness to the choice of regime model")
    return missing


def run_models() -> None:
    from src.diagnostics import robustness_runs

    steps = ("sanity", "phase7", "phase7b", "phase8a", "pairs")
    for _, folder in MODEL_ROWS:
        name = folder.rsplit("/", 1)[-1]
        if not folder.startswith("results/variants/") or (ROOT / folder / "tables" / "paired_all.csv").exists():
            continue
        existing = [k for k in ("simulation", "tables", "diagnostics", "placebo") if (ROOT / folder / k).exists()]
        if existing:
            raise SystemExit(f"{folder} already has {', '.join(existing)}/ but no paired_all.csv; not rerun")
        print(f"{name}: the result tables and the pairs ...", flush=True)
        _, _, minutes = robustness_runs.pipeline((name, None, steps))
        print(f"{name}: done in {minutes:.1f} min", flush=True)


def main() -> None:
    placebo_table()
    missing = model_table()
    print("written: thesis/figures_test/tab_6_placebo_trial.{tex,csv,png}, tab_6_robust_model_trial.{tex,csv,png}")
    print("left out (no paired_all.csv):", "; ".join(missing) or "none")


if __name__ == "__main__":
    import sys

    {"run_models": run_models, "tables": main}[sys.argv[1] if len(sys.argv) > 1 else "tables"]()
