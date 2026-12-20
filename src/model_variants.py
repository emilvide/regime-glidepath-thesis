"""Registry of the regime models (variants) and their settings, and the folders of their results.

A variant is one set of regime labels: consensus_5 is Consensus, consensus_2 is Consensus (lambda 5, 50),
jump_lambda<l> a single jump model and jump_macro_lambda20 the macro jump model. The HMM of the thesis,
hmm_raw_returns_vol, is estimated by diagnostics/hmm_benchmark.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


RENAMED = (
    ("returns_ensemble_all5", "consensus_5"),
    ("returns_ensemble_all3", "consensus_3"),
    ("returns_ensemble_atleast3", "consensus_3"),
    ("returns_ensemble_5_50", "consensus_2"),
    ("returns_ensemble", "scaled_ensemble"),
    ("returns_lambda", "jump_lambda"),
    ("macro_ensemble_atleast3", "macro_consensus_3"),
    ("macro_ensemble_all3", "macro_ensemble_all3"),
    ("macro_ensemble", "macro_scaled_ensemble_3"),
    ("macro_lambda", "jump_macro_lambda"),
)
_FORMER = (("macro_scaled_ensemble_3", "macro_ensemble"), ("macro_consensus_3", "macro_ensemble_atleast3"),
           ("consensus_5", "returns_ensemble_all5"),
           ("consensus_3", "returns_ensemble_all3"), ("consensus_2", "returns_ensemble_5_50"),
           ("scaled_ensemble", "returns_ensemble"), ("jump_macro_lambda", "macro_lambda"), ("jump_lambda", "returns_lambda"))
_START = r"(?<![A-Za-z0-9_])("


def _replace(pairs, text: str) -> str:
    table = dict(pairs)
    return re.sub(_START + "|".join(re.escape(a) for a, _ in pairs) + ")", lambda m: table[m.group(1)], text)


def renamed(text: str) -> str:
    return _replace(RENAMED, text)


def former(text: str) -> str:
    return _replace(_FORMER, text)

RESULTS_ROOT = ROOT / "results"
VARIANTS_ROOT = RESULTS_ROOT / "variants"
COMPARISON_ROOT = RESULTS_ROOT / "comparison"
DIAGNOSTICS_ROOT = RESULTS_ROOT / "diagnostics"
VALIDATION_ROOT = RESULTS_ROOT / "validation"
ROBUSTNESS_ROOT = RESULTS_ROOT / "robustness"
SENSITIVITY_ROOT = RESULTS_ROOT / "sensitivity"

KINDS = ("labels", "model", "simulation", "tables", "placebo", "figures", "diagnostics", "ablation")
REGIME_KINDS = ("labels", "model", "ablation")
VARIANT_ENV = "GLIDEPATH_VARIANT"
FIXED_LAMBDAS = (5.0, 20.0, 50.0)


MEMBER_LAMBDAS = (5.0, 10.0, 20.0, 35.0, 50.0)


MACRO_LAMBDAS = MEMBER_LAMBDAS


DEFAULT_TRAINING_START = "1970-01"
SENSITIVITY_TRAINING_START = "1963-01"


EARLY_TRAINING_START = "1937-01"
DESIGN_TEST_TRAINING_START = "1970-01"
TRAINING_START_ENV = "GLIDEPATH_TRAINING_START"


CURRENT_DESIGN = "current"
PRE_DESIGN = "pre_tilt_and_bonds"
CARRY_DESIGN = "private_investor_bonds_carry_hedged"
DESIGNS = (CURRENT_DESIGN, PRE_DESIGN, CARRY_DESIGN)
DESIGN_ENV = "GLIDEPATH_DESIGN"
SENSITIVITY_DESIGN_ENV = "GLIDEPATH_SENSITIVITY_DESIGN"
PRE_DESIGN_DIR = SENSITIVITY_ROOT / PRE_DESIGN
CARRY_DESIGN_DIR = SENSITIVITY_ROOT / CARRY_DESIGN


BOND_SPEC = "jump_bond_d"
BOND_LAMBDA = 20.0
BOND_LAMBDAS = (5.0, 20.0, 50.0)
LIMITATION_2022_ROOT = DIAGNOSTICS_ROOT / "limitation_2022"
BOND_MODEL_ROOT = LIMITATION_2022_ROOT / "bond_model"
DERIVED_BASES = ("jump_lambda20", "hmm_returns", "shu")
DESTINATION_SUFFIX = {"cash": "cash", "bond_signal": "bondsignal"}


PART3_BASE = "jump_lambda20"
ENSEMBLE = "scaled_ensemble"
REENTRY_MONTHS = (1, 3)
TREND_STRESS_MONTHS = (1, 3)


THREE_MEMBERS = ("jump_lambda5", "jump_lambda20", "jump_lambda50")
FIVE_MEMBERS = tuple(f"jump_lambda{lam:g}" for lam in MEMBER_LAMBDAS)
ENSEMBLE_MEMBERS = FIVE_MEMBERS

INFLATION_FLAGS = {"inflation_3pct": "high_3pct", "inflation_rising": "high_rising"}
INFLATION_SUFFIX = {"inflation_3pct": "inflation3pct", "inflation_rising": "inflationrising"}
FAST_CRASHES_ROOT = DIAGNOSTICS_ROOT / "fast_crashes"


MACRO_ENSEMBLE = "macro_scaled_ensemble_3"
MACRO_ENSEMBLE_BASE = "jump_macro_lambda20"
MACRO_ENSEMBLE_MEMBERS = ("jump_macro_lambda5", "jump_macro_lambda20", "jump_macro_lambda50")


MACRO_FIVE_MEMBERS = tuple(f"jump_macro_lambda{lam:g}" for lam in MACRO_LAMBDAS)
MACRO_SCALED = "macro_scaled_ensemble"
MACRO_ALL_FIVE = "macro_consensus_5"
MACRO_FINAL_MODELS = (MACRO_ALL_FIVE, MACRO_SCALED)
ENSEMBLES = (ENSEMBLE, MACRO_ENSEMBLE, MACRO_SCALED)


MACRO_CONSENSUS = "macro_consensus_3"


ALL_THREE = "consensus_3"
ALL_THREE_FORMER = ALL_THREE


ALL_FIVE = "consensus_5"
BOTH_5_50 = "consensus_2"
BOTH_MEMBERS = ("jump_lambda5", "jump_lambda50")
THRESHOLD_ENSEMBLES = (ALL_FIVE, ALL_THREE, BOTH_5_50)
MACRO_THRESHOLD_ENSEMBLES = (MACRO_ALL_FIVE,)
FORMER_NAMES: dict[str, str] = {}


MAIN_MODEL = ALL_FIVE
MAIN_SENSITIVITIES = (ALL_THREE, BOTH_5_50, ENSEMBLE, "jump_lambda20")
FINAL_MODELS = (MAIN_MODEL, *MAIN_SENSITIVITIES)
DISPLAY_NAMES = {ALL_FIVE: "Consensus", ALL_THREE: "Consensus (λ 5, 20, 50)", BOTH_5_50: "Consensus (λ 5, 50)",
                 "jump_lambda20": "λ20", ENSEMBLE: "Scaled ensemble",
                 MACRO_ALL_FIVE: "Macro Consensus", MACRO_CONSENSUS: "Macro Consensus (λ 5, 20, 50)",
                 MACRO_SCALED: "Macro scaled ensemble", MACRO_ENSEMBLE: "Macro scaled ensemble (λ 5, 20, 50)"}


FULL_NAMES = {ALL_FIVE: "Consensus (λ 5, 10, 20, 35, 50)", MACRO_ALL_FIVE: "Macro Consensus (λ 5, 10, 20, 35, 50)",
              ENSEMBLE: "Scaled ensemble (λ 5, 10, 20, 35, 50)",
              MACRO_SCALED: "Macro scaled ensemble (λ 5, 10, 20, 35, 50)"}


def display_name(name: str, full: bool = False) -> str:
    return FULL_NAMES.get(name, DISPLAY_NAMES.get(name, name)) if full else DISPLAY_NAMES.get(name, name)


MAIN_CANDIDATES = (ENSEMBLE, "jump_lambda50")
CONTEXT_VARIANTS = ("jump_lambda20", "hmm_returns")


CURRENT_DESIGN_STARTS = {EARLY_TRAINING_START: (*FIVE_MEMBERS, ENSEMBLE, ALL_FIVE, ALL_THREE, BOTH_5_50),
                         SENSITIVITY_TRAINING_START: (*MAIN_CANDIDATES, "jump_lambda20", ALL_FIVE, ALL_THREE,
                                                      BOTH_5_50)}


SHU_VALIDATION_VARIANTS = ("shu_val3", "shu_val5", "shu_val12", "shu_1se")


@dataclass(frozen=True)
class Variant:
    spec: str | None
    jump_penalty: float | None = None
    base: str | None = None
    destination: str = "bonds"
    reentry: int | None = None
    members: tuple[str, ...] | None = None
    trend_stress: int | None = None


    labels_note: str | None = None
    threshold: int | None = None
    labels_from: str | None = None
    counted: tuple[str, ...] | None = None
    rule: str | None = None


_BASES = {
    **{f"jump_lambda{lam:g}": Variant("jump_returns_only_d", lam) for lam in MEMBER_LAMBDAS},
    **{f"jump_macro_lambda{lam:g}": Variant("jump_long_macro_d", lam) for lam in MACRO_LAMBDAS},
    "hmm_returns": Variant("hmm_returns_only_d"),
    "hmm_macro": Variant("hmm_long_macro_d"),
    "shu": Variant(None),
}
_P3 = _BASES[PART3_BASE]
VARIANTS = {
    **_BASES,
    **{f"{b}_{suffix}": Variant(_BASES[b].spec, _BASES[b].jump_penalty, base=b, destination=d)
       for b in DERIVED_BASES for d, suffix in DESTINATION_SUFFIX.items()},
    **{f"{PART3_BASE}_reentry{k}m": Variant(_P3.spec, _P3.jump_penalty, base=PART3_BASE, reentry=k)
       for k in REENTRY_MONTHS},
    ENSEMBLE: Variant(_P3.spec, None, base=PART3_BASE, members=ENSEMBLE_MEMBERS),
    **{f"{PART3_BASE}_{suffix}": Variant(_P3.spec, _P3.jump_penalty, base=PART3_BASE, destination=d)
       for d, suffix in INFLATION_SUFFIX.items()},
    **{f"{PART3_BASE}_trendstress{k}m": Variant(_P3.spec, _P3.jump_penalty, base=PART3_BASE, trend_stress=k)
       for k in TREND_STRESS_MONTHS},
    **{name: Variant(None) for name in SHU_VALIDATION_VARIANTS},
    MACRO_ENSEMBLE: Variant(_BASES[MACRO_ENSEMBLE_BASE].spec, None, base=MACRO_ENSEMBLE_BASE,
                            members=MACRO_ENSEMBLE_MEMBERS),
    ALL_THREE: Variant(_P3.spec, None, threshold=3, counted=THREE_MEMBERS, rule="de-risk only when all three members "
                       "(the returns-only jump models at lambda 5, 20 and 50) are stressed; binary tilt"),
    ALL_FIVE: Variant(_P3.spec, None, threshold=5, counted=FIVE_MEMBERS, rule="de-risk only when all five members "
                      "(the returns-only jump models at lambda 5, 10, 20, 35 and 50) are stressed; binary tilt"),
    BOTH_5_50: Variant(_P3.spec, None, threshold=2, counted=BOTH_MEMBERS, rule="de-risk only when both members (the "
                       "returns-only jump models at lambda 5 and 50) are stressed; binary tilt"),
    MACRO_SCALED: Variant(_BASES[MACRO_ENSEMBLE_BASE].spec, None, base=MACRO_ENSEMBLE_BASE, members=MACRO_FIVE_MEMBERS),
    MACRO_ALL_FIVE: Variant(_BASES[MACRO_ENSEMBLE_BASE].spec, None, threshold=5, counted=MACRO_FIVE_MEMBERS,
                            rule="de-risk only when all five members (the macro jump models at lambda 5, 10, 20, 35 "
                                 "and 50) are stressed; binary tilt"),
}
DEFAULT = "jump_lambda5"
REGIME_VARIANTS = tuple(n for n, v in VARIANTS.items()
                        if v.spec is not None and v.base is None and v.threshold is None)
PART3_VARIANTS = tuple(n for n, v in VARIANTS.items() if v.base == PART3_BASE and (
    v.reentry is not None or v.members is not None or v.destination in INFLATION_FLAGS))
PART3_FOLLOWUP_VARIANTS = tuple(n for n, v in VARIANTS.items() if v.base == PART3_BASE and v.trend_stress is not None)
DERIVED_VARIANTS = tuple(n for n, v in VARIANTS.items() if v.base is not None and v.members is None
                         and n not in PART3_VARIANTS + PART3_FOLLOWUP_VARIANTS)

TRAINING_START_VARIANTS = (*REGIME_VARIANTS, ENSEMBLE, MACRO_ENSEMBLE, *THRESHOLD_ENSEMBLES, MACRO_SCALED,
                           *MACRO_THRESHOLD_ENSEMBLES)


CURRENT_DESIGN_STARTS[SENSITIVITY_TRAINING_START] = TRAINING_START_VARIANTS

DESIGN_TEST_VARIANTS = tuple(n for n in DERIVED_VARIANTS + PART3_VARIANTS + PART3_FOLLOWUP_VARIANTS if n != ENSEMBLE)


DESIGN_VARIANTS = (*TRAINING_START_VARIANTS, "shu", *SHU_VALIDATION_VARIANTS)


BENCHMARK_VARIANTS = {"hmm_raw_returns_vol": Variant("hmm_raw_returns_vol_d")}
FIXED_VARIANTS = tuple(BENCHMARK_VARIANTS)


PHASE_R_ROOT = ROBUSTNESS_ROOT / "phase_r"
PHASE_R_CANDIDATES = (PART3_BASE, ENSEMBLE)
PHASE_R_TRAINING_START = DEFAULT_TRAINING_START
_RO = "jump_returns_only_d"
NEIGHBOUR_LAMBDAS = (10.0, 35.0, 100.0)
WIDE_ENSEMBLE = f"{ENSEMBLE}_wide"
WIDE_ENSEMBLE_MEMBERS = ("jump_lambda5", "jump_lambda10", "jump_lambda20", "jump_lambda50", "jump_lambda100")
NARROW_MEMBERS = ("jump_lambda10", "jump_lambda20", "jump_lambda35")
WINDOW_SUFFIX = {"rolling_30y": "rolling30y", "frozen": "frozen"}

_PHASE_R = {


    **{f"jump_lambda{lam:g}_price": ("price_labels", Variant(_RO, lam, labels_note="price")) for lam in MEMBER_LAMBDAS},
    "scaled_ensemble_price": ("price_labels", Variant(_RO, None, base=PART3_BASE, labels_note="price",
                                                       members=tuple(f"{m}_price" for m in ENSEMBLE_MEMBERS))),


    **{f"{ENSEMBLE}_atleast{k}": ("ensemble_thresholds", Variant(_RO, None, threshold=k)) for k in (1, 2)},


    **{f"jump_lambda{lam:g}": ("lambda_neighbours", Variant(_RO, lam)) for lam in NEIGHBOUR_LAMBDAS
       if lam not in MEMBER_LAMBDAS},
    WIDE_ENSEMBLE: ("lambda_neighbours", Variant(_RO, None, base=PART3_BASE, members=WIDE_ENSEMBLE_MEMBERS)),

    **{f"jump_lambda{lam:g}_{WINDOW_SUFFIX[w]}": ("windows", Variant(_RO, lam, labels_note=w))
       for w in WINDOW_SUFFIX for lam in MEMBER_LAMBDAS},
    **{f"{ENSEMBLE}_{WINDOW_SUFFIX[w]}": ("windows", Variant(_RO, None, base=PART3_BASE, labels_note=w, members=tuple(
        f"{m}_{WINDOW_SUFFIX[w]}" for m in ENSEMBLE_MEMBERS))) for w in WINDOW_SUFFIX},


    **{f"{ENSEMBLE}_{suffix}": ("ensemble_design_tests", Variant(_RO, None, base=PART3_BASE, members=ENSEMBLE_MEMBERS,
                                                                labels_from=ENSEMBLE, destination=d))
       for d, suffix in {**DESTINATION_SUFFIX, **INFLATION_SUFFIX}.items()},
    **{f"{ENSEMBLE}_reentry{k}m": ("ensemble_design_tests", Variant(_RO, None, base=PART3_BASE, members=ENSEMBLE_MEMBERS,
                                                                   labels_from=ENSEMBLE, reentry=k))
       for k in REENTRY_MONTHS},
    **{f"{ENSEMBLE}_trendstress{k}m": ("ensemble_design_tests", Variant(
        _RO, None, base=PART3_BASE, members=ENSEMBLE_MEMBERS, labels_from=ENSEMBLE, trend_stress=k))
       for k in TREND_STRESS_MONTHS},


    **{f"{ALL_THREE_FORMER}_{note.replace('_', '')}": ("ensemble_all3", Variant(_RO, None, threshold=3,
                                                                                  labels_note=note))
       for note in WINDOW_SUFFIX},


    f"{ALL_THREE_FORMER}_price": ("ensemble_all3_battery", Variant(_RO, None, threshold=3, labels_note="price")),


    **{f"{ENSEMBLE}_narrow_atleast{k}": ("ensemble_all3_battery", Variant(_RO, None, threshold=k, counted=NARROW_MEMBERS))
       for k in (2, 3)},
    f"{ENSEMBLE}_wide_atleast5": ("ensemble_all3_battery", Variant(_RO, None, threshold=5, counted=WIDE_ENSEMBLE_MEMBERS)),


    **{f"{MACRO_CONSENSUS}{suffix}": ("macro_ensemble_all3", Variant(
        "jump_long_macro_d", None, threshold=3, counted=MACRO_ENSEMBLE_MEMBERS, labels_note=note))
       for suffix, note in (("", None), ("_training1963", "training_1963"))},


    **{f"{ALL_THREE_FORMER}_{suffix}": ("ensemble_all3_design_tests", Variant(
        _RO, None, threshold=3, labels_from=ALL_THREE, destination=d))
       for d, suffix in {**DESTINATION_SUFFIX, **INFLATION_SUFFIX}.items()},
    **{f"{ALL_THREE_FORMER}_reentry{k}m": ("ensemble_all3_design_tests", Variant(
        _RO, None, threshold=3, labels_from=ALL_THREE, reentry=k)) for k in REENTRY_MONTHS},
    **{f"{ALL_THREE_FORMER}_trendstress{k}m": ("ensemble_all3_design_tests", Variant(
        _RO, None, threshold=3, labels_from=ALL_THREE, trend_stress=k)) for k in TREND_STRESS_MONTHS},
}


for _model, _k, _counted in ((ALL_FIVE, 5, FIVE_MEMBERS), (BOTH_5_50, 2, BOTH_MEMBERS)):
    for _note, _suffix in (("price", "price"), *WINDOW_SUFFIX.items()):
        _PHASE_R[f"{_model}_{_suffix}"] = ("consensus_versions", Variant(_RO, None, threshold=_k, counted=_counted,
                                                                         labels_note=_note))
    for _d, _suffix in {**DESTINATION_SUFFIX, **INFLATION_SUFFIX}.items():
        _PHASE_R[f"{_model}_{_suffix}"] = ("consensus_design_tests", Variant(
            _RO, None, threshold=_k, counted=_counted, labels_from=_model, destination=_d))
    for _m in REENTRY_MONTHS:
        _PHASE_R[f"{_model}_reentry{_m}m"] = ("consensus_design_tests", Variant(
            _RO, None, threshold=_k, counted=_counted, labels_from=_model, reentry=_m))
    for _m in TREND_STRESS_MONTHS:
        _PHASE_R[f"{_model}_trendstress{_m}m"] = ("consensus_design_tests", Variant(
            _RO, None, threshold=_k, counted=_counted, labels_from=_model, trend_stress=_m))
ENSEMBLE_DESIGN_TESTS = tuple(n for n, (g, _) in _PHASE_R.items() if g == "ensemble_design_tests")
ALL_THREE_STABILITY = tuple(n for n, (g, _) in _PHASE_R.items() if g == "ensemble_all3")
ALL_THREE_PRICE = f"{ALL_THREE_FORMER}_price"
MACRO_ALL_THREE = (MACRO_CONSENSUS, f"{MACRO_CONSENSUS}_training1963")
ALL_THREE_COMPOSITIONS = (f"{ENSEMBLE}_narrow_atleast3", f"{ENSEMBLE}_narrow_atleast2", f"{ENSEMBLE}_wide_atleast5")
ALL_THREE_DESIGN_TESTS = tuple(n for n, (g, _) in _PHASE_R.items() if g == "ensemble_all3_design_tests")

ALL_THREE_VERSIONS = {"price": ALL_THREE_PRICE}
PHASE_R_VARIANTS = {name: v for name, (_, v) in _PHASE_R.items()}
PHASE_R_GROUPS = {name: group for name, (group, _) in _PHASE_R.items()}
_REGISTRY = {**VARIANTS, **PHASE_R_VARIANTS, **BENCHMARK_VARIANTS}


@dataclass(frozen=True)
class Case:
    folder: str
    variants: tuple[str, ...]
    block_length: int | None = None
    seed: int | None = None
    tilt: str | None = None
    control_d: bool = False
    bootstrap_placebo: bool = False


SECOND_SEED = 20261002
BLOCK_LENGTHS = (12, 24, 60)


DESIGN_TEST_CASE_VARIANTS = tuple(n for n in DESIGN_TEST_VARIANTS if VARIANTS[n].base == PART3_BASE)


CASES = {
    "design_tests": Case("design_tests", DESIGN_TEST_CASE_VARIANTS),
    **{f"block{b}": Case(f"bootstrap/block{b}", FINAL_MODELS, block_length=b, control_d=True) for b in BLOCK_LENGTHS},
    "seed2": Case("bootstrap/seed2", FINAL_MODELS, seed=SECOND_SEED, control_d=True, bootstrap_placebo=True),

    **{f"risk_{v}": Case(f"risk_bucket/{v}", FINAL_MODELS, tilt=f"risk_{v}", control_d=True) for v in ("a", "b")},
}
STABILITY_CASES = (*(f"block{b}" for b in BLOCK_LENGTHS), "seed2")
RISK_CASES = ("risk_a", "risk_b")
CASE_ENV = "GLIDEPATH_CASE"
WORKERS_ENV = "GLIDEPATH_MAX_WORKERS"


def workers(n: int | None = None) -> int:
    cap = int(os.environ.get(WORKERS_ENV) or os.cpu_count() or 1)
    return max(1, min(cap, n if n is not None else (os.cpu_count() or 1)))


def _known(name: str) -> str:
    if name not in _REGISTRY:
        raise ValueError(f"unknown variant {name!r}; known: {', '.join(_REGISTRY)}")
    return name


def phase_r(name: str | None = None) -> bool:
    return resolve(name) in PHASE_R_VARIANTS


def threshold(name: str | None = None) -> int | None:
    return _REGISTRY[resolve(name)].threshold


def counted(name: str | None = None) -> tuple[str, ...]:
    return _REGISTRY[resolve(name)].counted or THREE_MEMBERS


def rule(name: str | None = None) -> str | None:
    return _REGISTRY[resolve(name)].rule


def tagged_names(name: str | None = None) -> tuple[str, ...]:
    name = resolve(name)
    aliases = [old + name[len(new):] for old, new in RENAMED if name.startswith(new) and renamed(old + name[len(new):]) == name]
    return tuple(dict.fromkeys([name, *aliases]))


def case_setting() -> str | None:
    found = os.environ.get(CASE_ENV) or None
    if found is not None and found not in CASES:
        raise ValueError(f"unknown case {found!r}; known: {', '.join(CASES)}")
    return found


def use_case(case: str | None) -> None:
    if case is None:
        os.environ.pop(CASE_ENV, None)
        return
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}; known: {', '.join(CASES)}")
    os.environ[CASE_ENV] = case


def active_case() -> Case | None:
    found = case_setting()
    return None if found is None else CASES[found]


def in_case(name: str | None = None) -> bool:
    case = active_case()
    return case is not None and resolve(name) in case.variants


def case_dir(name: str) -> Path:
    case = active_case()
    if case is None:
        raise ValueError("no the robustness runs case is set")
    return PHASE_R_ROOT / case.folder / FORMER_NAMES.get(name, name)


def bootstrap_seed() -> int | None:
    case = active_case()
    return None if case is None else case.seed


def block_length() -> int | None:
    case = active_case()
    return None if case is None else case.block_length


def tilt_setting() -> str | None:
    case = active_case()
    return None if case is None else case.tilt


def current() -> str:
    return _known(os.environ.get(VARIANT_ENV) or DEFAULT)


def use(name: str) -> None:
    os.environ[VARIANT_ENV] = _known(name)


def resolve(name: str | None = None) -> str:
    return current() if name is None else _known(name)


def _month(start: str) -> str:
    return str(pd.Period(start, "M"))


def training_start_setting() -> str:
    return _month(os.environ.get(TRAINING_START_ENV) or DEFAULT_TRAINING_START)


def use_training_start(start: str) -> None:
    os.environ[TRAINING_START_ENV] = _month(start)


def training_start(name: str | None = None) -> str | None:
    name = resolve(name)
    if name in DESIGN_TEST_VARIANTS:
        return DESIGN_TEST_TRAINING_START
    if name in PHASE_R_VARIANTS or name in FIXED_VARIANTS:
        return PHASE_R_TRAINING_START
    return training_start_setting() if name in TRAINING_START_VARIANTS else None


def design_setting() -> str:
    found = os.environ.get(DESIGN_ENV) or CURRENT_DESIGN
    if found not in DESIGNS:
        raise ValueError(f"unknown design {found!r}; known: {', '.join(DESIGNS)}")
    return found


def use_design(design: str) -> None:
    if design not in DESIGNS:
        raise ValueError(f"unknown design {design!r}; known: {', '.join(DESIGNS)}")
    os.environ[DESIGN_ENV] = design


def sensitivity_design_setting() -> str:
    found = os.environ.get(SENSITIVITY_DESIGN_ENV) or PRE_DESIGN
    if found not in (PRE_DESIGN, CURRENT_DESIGN):
        raise ValueError(f"unknown sensitivity design {found!r}; known: {PRE_DESIGN}, {CURRENT_DESIGN}")
    return found


def use_sensitivity_design(design: str) -> None:
    if design not in (PRE_DESIGN, CURRENT_DESIGN):
        raise ValueError(f"unknown sensitivity design {design!r}; known: {PRE_DESIGN}, {CURRENT_DESIGN}")
    os.environ[SENSITIVITY_DESIGN_ENV] = design


def design(name: str | None = None, start: str | None = None) -> str:
    name = resolve(name)
    start = training_start(name) if start is None else _month(start)
    if name in PHASE_R_VARIANTS or name in FIXED_VARIANTS or (in_case(name) and start == DEFAULT_TRAINING_START):
        if design_setting() != CURRENT_DESIGN:
            raise ValueError(f"{name}: the robustness runs results have only the {CURRENT_DESIGN} design")
        return CURRENT_DESIGN
    if name in DESIGN_VARIANTS and (name not in TRAINING_START_VARIANTS or start == DEFAULT_TRAINING_START):
        return design_setting()
    if name in CURRENT_DESIGN_STARTS.get(start, ()):
        if start == EARLY_TRAINING_START:
            if design_setting() != CURRENT_DESIGN:
                raise ValueError(f"the {start} training start has only the {CURRENT_DESIGN} design")
            return CURRENT_DESIGN
        return sensitivity_design_setting()
    return PRE_DESIGN


def _design_of(name: str | None, start: str | None) -> str:
    return design(name, start)


def sensitivity_dir(start: str, design: str = PRE_DESIGN) -> Path:
    period = pd.Period(start, "M")
    folder = f"training_{period.year}" if period.month == 1 else f"training_{period}"
    if design == CURRENT_DESIGN and _month(start) != EARLY_TRAINING_START:
        folder += "_current_design"
    return SENSITIVITY_ROOT / folder


def standalone(name: str | None = None) -> bool:
    return _REGISTRY[resolve(name)].spec is None


def spec(name: str | None = None) -> str:
    found = _REGISTRY[resolve(name)].spec
    if found is None:
        raise ValueError(f"variant {resolve(name)!r} has no specification in specs/")
    return found


def label_spec(name: str | None = None) -> str:
    found = _REGISTRY[resolve(name)]
    if found.threshold is not None:
        note = "" if found.labels_note is None else f"[{found.labels_note}]"
        suffix = {"bond_signal": f"+{BOND_SPEC}", **{d: "+CPIAUCSL" for d in INFLATION_FLAGS}}.get(destination(name), "")
        return "ensemble(" + ",".join(counted(name)) + f"){note}>={found.threshold}" + suffix
    if members(name) is not None:
        suffix = {"bond_signal": f"+{BOND_SPEC}", **{d: "+CPIAUCSL" for d in INFLATION_FLAGS}}.get(destination(name), "")
        return "ensemble(" + ",".join(members(name)) + ")" + suffix
    if found.labels_note is not None:
        return f"{spec(name)}[{found.labels_note}]"
    if base(name) != resolve(name):
        equity = label_spec(base(name))
        if destination(name) == "bond_signal":
            return f"{equity}+{BOND_SPEC}"
        return f"{equity}+CPIAUCSL" if destination(name) in INFLATION_FLAGS else equity
    return resolve(name) if standalone(name) else spec(name)


def base(name: str | None = None) -> str:
    return _REGISTRY[resolve(name)].base or resolve(name)


def destination(name: str | None = None) -> str:
    return _REGISTRY[resolve(name)].destination


def reentry(name: str | None = None) -> int | None:
    return _REGISTRY[resolve(name)].reentry


def trend_stress(name: str | None = None) -> int | None:
    return _REGISTRY[resolve(name)].trend_stress


def trailing_months(name: str | None = None) -> int | None:
    return reentry(name) if reentry(name) is not None else trend_stress(name)


def members(name: str | None = None) -> tuple[str, ...] | None:
    return _REGISTRY[resolve(name)].members


def scaled(name: str | None = None) -> bool:
    return members(name) is not None


def inflation_flag(name: str | None = None) -> str | None:
    return INFLATION_FLAGS.get(destination(name))


def original_rule(name: str | None = None) -> bool:
    return destination(name) == "bonds" and trailing_months(name) is None and not scaled(name)


def jump_penalty(name: str | None = None) -> float | None:
    return _REGISTRY[resolve(name)].jump_penalty


def lam(name: str | None = None) -> float:
    value = jump_penalty(name)
    return float("nan") if value is None else float(value)


def results_dir(name: str | None = None, start: str | None = None, design: str | None = None) -> Path:
    name = resolve(name)
    if name in PHASE_R_VARIANTS:
        return PHASE_R_ROOT / PHASE_R_GROUPS[name] / name
    start = training_start(name) if start is None else _month(start)
    if name in TRAINING_START_VARIANTS and start != DEFAULT_TRAINING_START:
        found = _design_of(name, start) if design is None else design
        return sensitivity_dir(start, found if name in CURRENT_DESIGN_STARTS.get(start, ()) else PRE_DESIGN) / name
    design = design_setting() if design is None else design
    if name in DESIGN_VARIANTS and design == PRE_DESIGN:
        return PRE_DESIGN_DIR / name
    if name in DESIGN_VARIANTS and design == CARRY_DESIGN:
        return CARRY_DESIGN_DIR / name
    return VARIANTS_ROOT / name


def subdir(kind: str, name: str | None = None, start: str | None = None, design: str | None = None) -> Path:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; known: {', '.join(KINDS)}")
    found = training_start(name) if start is None else _month(start)
    if (in_case(name) and kind not in REGIME_KINDS and found == DEFAULT_TRAINING_START
            and (design or design_setting()) == CURRENT_DESIGN):
        return case_dir(resolve(name)) / kind
    if resolve(name) in TRAINING_START_VARIANTS and found != DEFAULT_TRAINING_START:

        return results_dir(name, start, PRE_DESIGN if kind in REGIME_KINDS else design) / kind
    design = design_setting() if design is None else design
    if design == CARRY_DESIGN and kind in (*REGIME_KINDS, "figures"):
        design = CURRENT_DESIGN
    return results_dir(name, start, design) / kind


def base_dir(kind: str, name: str | None = None) -> Path:
    start = training_start(name)
    return subdir(kind, base(name), start if base(name) in TRAINING_START_VARIANTS else None,
                  None if kind in REGIME_KINDS else design(name))


def labels_path(name: str | None = None) -> Path:
    labels_from = _REGISTRY[resolve(name)].labels_from
    if labels_from is not None:
        return labels_path(labels_from)
    if scaled(name):
        return subdir("labels", name) / "labels_monthly.csv"
    return base_dir("labels", name) / "labels_monthly.csv"


def bond_model_dir(lam: float = BOND_LAMBDA) -> Path:
    return BOND_MODEL_ROOT / f"lambda{lam:g}"


def bond_labels_path(name: str | None = None) -> Path | None:
    return bond_model_dir() / "labels" / "labels_monthly.csv" if destination(name) == "bond_signal" else None


def tag(table: pd.DataFrame, name: str | None = None) -> pd.DataFrame:
    out = table.copy()
    for column, value in (("label_spec", label_spec(name)), ("lambda", lam(name)), ("variant", resolve(name))):
        if column in out.columns:
            raise ValueError(f"table already has a {column} column")
        out.insert(0, column, value)
    return out


def parse_cli(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant")
    parser.add_argument("--training-start")
    parser.add_argument("--design", choices=DESIGNS)
    parser.add_argument("--sensitivity-design", choices=(PRE_DESIGN, CURRENT_DESIGN))
    parser.add_argument("--case", choices=tuple(CASES))
    args, rest = parser.parse_known_args(argv)
    if args.case is not None:
        use_case(args.case)
    if args.variant is not None:
        use(args.variant)
    if args.training_start is not None:
        use_training_start(args.training_start)
    if args.design is not None:
        use_design(args.design)
    if args.sensitivity_design is not None:
        use_sensitivity_design(args.sensitivity_design)
    return rest


def check_tagged(table: pd.DataFrame, what: str, name: str | None = None) -> None:
    for column in ("variant", "label_spec"):
        if column not in table.columns:
            raise ValueError(f"{what} has no {column} column; rerun it")
    found = sorted({renamed(v) for v in table["variant"].astype(str).unique()})
    if len(found) != 1 or found[0] != resolve(name):
        raise ValueError(f"{what} was produced by the variant {', '.join(found)}, not {resolve(name)}")
    specs = sorted({renamed(v) for v in table["label_spec"].astype(str).unique()})
    if specs != [label_spec(name)]:
        raise ValueError(f"{what} was produced with the labels of {', '.join(specs)}, not {label_spec(name)}")
