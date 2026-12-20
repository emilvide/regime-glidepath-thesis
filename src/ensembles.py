"""Combined labels of several jump models. Consensus is stressed in a month only when all five jump models
(lambda 5, 10, 20, 35 and 50) are stressed on its last trading day (section 5.1.2).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src import model_variants

NOTE_SUFFIX = {"price": "price", **model_variants.WINDOW_SUFFIX}
FINAL_ENSEMBLES = (*model_variants.THRESHOLD_ENSEMBLES, model_variants.ENSEMBLE)


def members_of(name: str | None = None) -> tuple[str, ...]:
    """The jump models whose labels a combined model reads; for Consensus, the five jump models."""
    name = model_variants.resolve(name)
    if model_variants.scaled(name):
        return model_variants.members(name)
    note = model_variants._REGISTRY[name].labels_note
    counted = model_variants.counted(name)
    if note is None:
        return counted
    if note not in NOTE_SUFFIX:
        raise ValueError(f"{name}: no member version for the labels note {note!r}")
    return tuple(f"{m}_{NOTE_SUFFIX[note]}" for m in counted)


def _member_labels(members: tuple[str, ...], kind: str) -> pd.DataFrame | None:
    """The members' labels side by side, one column per member."""
    frames = {}
    for m in members:
        path = model_variants.labels_path(m) if kind == "monthly" else model_variants.subdir("labels", m) / "labels_daily.csv"
        if not path.exists():
            if kind == "monthly":
                raise FileNotFoundError(f"{m}: no monthly labels at {path}")
            return None
        frames[m] = pd.read_csv(path, index_col="Date", parse_dates=True)["label"]
    index = frames[members[0]].index
    if any(not f.index.equals(index) for f in frames.values()):
        raise ValueError(f"the members' {kind} labels have different dates")
    return pd.DataFrame({f"label_{m}": f.astype(int) for m, f in frames.items()}, index=index).rename_axis("Date")


def threshold_labels(name: str | None = None, kind: str = "monthly") -> pd.DataFrame | None:
    """The combined label: stressed when at least the required number of members are stressed. Consensus requires
    all five, so it is stressed only when every member is, and calm as soon as one is calm."""
    name = model_variants.resolve(name)
    members = _member_labels(members_of(name), kind)
    if members is None:
        return None
    count = members.sum(axis=1).astype(int)
    out = pd.DataFrame({"label": (count >= model_variants.threshold(name)).astype(int), "members_stressed": count},
                       index=members.index)
    return pd.concat([out, members], axis=1)


def scaled_labels(name: str | None = None) -> pd.DataFrame:
    from src.diagnostics import crash_reentry_rules
    return crash_reentry_rules.ensemble_labels(model_variants.resolve(name))


def summary(name: str, monthly: pd.DataFrame) -> dict:
    from src import regime
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml")
    split = pd.Period(spec.training_end, "M").start_time
    labels = monthly["label"].astype(int)
    out = {"variant": name, "label_spec": model_variants.label_spec(name), "members": list(members_of(name)),
           "training_start": model_variants.training_start(name), "training_end": spec.training_end, "lambda": None,
           "fitted": "no new fit: a rule on the members' stored labels (src/ensembles.py)",
           "properties": {"training": regime.persistence(labels[labels.index <= split]),
                          "analysis": regime.persistence(labels[labels.index > split])}}
    if model_variants.scaled(name):
        out.update({"rule": "the stressed share of the members; delta = delta_max x (1 - 2 x share)", "tilt": "scaled"})
    else:
        out.update({"rule": model_variants.rule(name) or f"stressed when at least {model_variants.threshold(name)} members are",
                    "threshold": model_variants.threshold(name), "tilt": "binary"})
    return out


def write(name: str | None = None) -> list[Path]:
    """Write the combined model's labels to its results folder."""
    name = model_variants.resolve(name)
    folder = model_variants.subdir("labels", name)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    if model_variants.scaled(name):
        monthly = scaled_labels(name)
    else:
        monthly = threshold_labels(name, "monthly")
        daily = threshold_labels(name, "daily")
        if daily is not None:
            daily.to_csv(folder / "labels_daily.csv")
            paths.append(folder / "labels_daily.csv")
    path = model_variants.labels_path(name)
    monthly.to_csv(path, float_format="%.10f")
    paths.append(path)
    model = model_variants.subdir("model", name)
    model.mkdir(parents=True, exist_ok=True)
    (model / "fit_summary.json").write_text(json.dumps(summary(name, monthly), indent=1, default=str) + "\n",
                                            encoding="utf-8")
    paths.append(model / "fit_summary.json")
    for p in paths:
        print(p.relative_to(model_variants.ROOT).as_posix())
    return paths


def gate_all_three() -> None:
    stored = pd.read_csv(model_variants.labels_path(model_variants.ALL_THREE), index_col="Date", parse_dates=True)
    mine = threshold_labels(model_variants.ALL_THREE)
    for col in ("label", "members_stressed"):
        if not mine[col].reindex(stored.index).astype(int).equals(stored[col].astype(int)):
            raise AssertionError(f"gate: {model_variants.ALL_THREE}'s {col} from its members differs from the stored labels")
    print(f"gate: {model_variants.ALL_THREE} reproduced from its members ({len(stored)} months)")


PRICE_LABELS = model_variants.DIAGNOSTICS_ROOT / "total_return" / "price_labels_monthly.csv"


def write_price_members() -> None:
    price = pd.read_csv(PRICE_LABELS, index_col="Date", parse_dates=True)
    for member in model_variants.FIVE_MEMBERS:
        name = f"{member}_price"
        path = model_variants.subdir("labels", name) / "labels_monthly.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        price[[member]].rename(columns={member: "label"}).astype(int).rename_axis("Date").to_csv(path)
        print(path.relative_to(model_variants.ROOT).as_posix())


def main(names: list[str]) -> None:
    """Build the combined labels named on the command line (Consensus by default)."""
    names = names or list(FINAL_ENSEMBLES)
    if any(model_variants._REGISTRY[model_variants.resolve(n)].labels_note == "price" or n.endswith("_price") for n in names):
        write_price_members()
    if model_variants.training_start_setting() == model_variants.DEFAULT_TRAINING_START and model_variants.ALL_THREE in names:
        gate_all_three()
    for name in names:
        model_variants.use(name)
        write(name)


if __name__ == "__main__":
    main(model_variants.parse_cli(sys.argv[1:]))
