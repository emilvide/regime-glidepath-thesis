# regime-glidepath-thesis

Code for the master's thesis *Regime-Based Asset Allocation for Danish Pension Savers: A Machine Learning Approach* (Department of Economics, University of Copenhagen, December 2026).

The thesis asks whether a regime model can identify calm and stressed markets in real time, and whether tilting the equity share of a pension glide path with its signal improves the saver's pension. Every module starts with a short description of what it does and which tables and figures it is used for.

## Setup

Python 3.12 (see `.python-version`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Names used in the code

| In the code | In the thesis |
|---|---|
| Strategy A | Benchmark (Sampension's glide path) |
| Strategy B | Momentum |
| Strategy C | The glide path tilted by a regime model (Consensus in the main results) |
| Strategy D | Volatility control |
| variant | One regime model and its labels, with its results in `results/variants/<name>/` |
| `consensus_5` | Consensus: stressed only when all five jump models are |
| `consensus_2` | Consensus (λ 5, 50) |
| `jump_lambda<λ>` | A single jump model with jump penalty λ |
| `jump_macro_lambda20` | The macro jump model |
| `hmm_raw_returns_vol` | The hidden Markov model |
| `delta_max` | The band (0.05 is ±5pp) |
| phase 7 paths | The 5,000 simulated working lives |

The code also contains a two-asset portfolio (A2 to D2) and some analyses from earlier stages of the project. They are not reported in the thesis, and their modules say so.

## Where each part of the thesis comes from

| Thesis | Module |
|---|---|
| **Chapter 4** | |
| Data, the benchmark glide path and the contributions | `src/build_data.py`, `src/portfolio.py` |
| The benchmark against Sampension's reported returns, at 55 and at other ages | `src/validation_benchmark.py`, `src/validation_sampension_alternatives.py` |
| Sampension's alternatives against our indices (appendix) | `src/validation_sampension_alternatives.py` |
| Skewness and excess kurtosis (appendix) | `src/appendix_return_moments.py` |
| Real wage growth (appendix) | `src/diagnostics/real_wages.py` |
| **Chapter 5** | |
| Estimation and online labels of the jump models and the HMM | `src/regime.py`, specifications in `specs/` |
| Consensus | `src/ensembles.py` |
| Accuracy of Consensus and the other regime models, other datings | `src/diagnostics/regime_accuracy.py` |
| The HMM | `src/diagnostics/hmm_benchmark.py` |
| Other estimation choices | `src/diagnostics/training_start.py`, `src/diagnostics/robustness_runs.py` |
| The monthly jump penalty of Shu et al. (2024) (appendix) | `src/shu_monthly_lambda.py` |
| Validation periods before 2000 (appendix) | `src/diagnostics/validation_periods.py` |
| Bear markets by training period (appendix) | `src/appendix_bear_markets.py` |
| **Chapter 6** | |
| The block bootstrap of 5,000 working lives | `src/bootstrap.py` |
| The strategies on the simulated paths | `src/simulate_strategies.py`, `src/portfolio.py`, `src/volatility_control.py` |
| Wealth at retirement, return, risk and trading | `src/results_tables.py`, `src/diagnostics/utility_comparison.py` (certainty equivalent, CVaR) |
| Results path by path | `src/diagnostics/per_path_summary.py` |
| The historical path | `src/diagnostics/historical_path.py` |
| Exposure and timing | `src/diagnostics/robustness_tests.py` |
| Wider bands | `src/diagnostics/wide_bands.py` |
| Placebo test | `src/placebo_reorderings.py`, `src/placebo_net_of_costs.py`, `src/placebo_all_measures.py` |
| Test on alternative histories | `src/diagnostics/significance_alternative_histories.py` |
| Choice of regime model | `src/robustness_model_choice.py` |
| Estimation choices, simulation and portfolio assumptions | `src/diagnostics/robustness_runs.py`, `src/diagnostics/robustness_tests.py`, `src/diagnostics/portfolio_assumptions.py` |
| **All figures** | `src/thesis_exhibits.py`, `src/figures_chapter_6.py` (Figs 6.2, 6.4 and 6.5) |

## Data

Only public data are included, in `data/raw/`:

- `fred/`: series from FRED (Federal Reserve Bank of St. Louis), among them the three-month Treasury bill rate (DTB3), Treasury yields, Baa yields, the DKK/USD exchange rate and SOFR;
- `dst/`: tables from Statistics Denmark (LONS50 pension contributions, the consumer price indices PRIS01, PRIS113 and PRIS8, and the earnings and compensation tables used for real wage growth);
- `french/`: the daily Fama/French factors from Kenneth French's data library, for the risk-free rate before 1954.

The following inputs are not included, since they are licensed or were provided to us for the thesis and cannot be redistributed. To rerun the analysis, place them in `data/raw/` under the names that `src/build_data.py` expects:

- `bloomberg/`: monthly total return indices (MSCI World and Emerging Markets gross, Bloomberg Euro Aggregate Treasury, the Nykredit mortgage index, Bloomberg Global Aggregate Corporate and Global High Yield, J.P. Morgan EMBI Global, LPX50, NMX30 Infrastructure Global, FTSE EPRA Nareit Developed), one-month CIBOR and USD LIBOR, and the daily S&P 500 total return index. Tickers are listed in the thesis, Table A.1.
- `sampension/`: Sampension's strategic and actual allocation by age (published on faktaompension.dk, shown in the thesis, Table 4.1), its reported returns and the returns on its alternatives.

## Running the analysis

The modules are run from the repository root with `python -m`, for example:

```bash
python -m src.build_data                                  # processed data
python -m src.regime --variant jump_lambda20              # one jump model's labels
python -m src.ensembles --variant consensus_5             # Consensus from its members' labels
python -m src.simulate_strategies --variant consensus_5   # the strategies on the 5,000 paths
python -m src.results_tables --variant consensus_5        # summary tables
python -m src.thesis_exhibits thesis                      # the ten figures of the thesis
```

The other modules in the table write their results to `results/` in the same way. Some tests read stored results and fail until the analysis has been run.
