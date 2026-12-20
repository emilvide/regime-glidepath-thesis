"""Writes a reference workbook of the processed data with the calculations as Excel formulas (called by build_data).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src import style

FONT = Font(name="Arial", size=10)
FONT_BOLD = Font(name="Arial", size=10, bold=True)
FONT_TITLE = Font(name="Arial", size=12, bold=True)
HEADER_FILL = PatternFill("solid", start_color=style.excel(style.TABLE_GROUP))


FORMATS = {
    "pct": "0.00%",
    "pct1": "0.0%",
    "pp": "0.00",
    "dec4": "0.0000",
    "level": "#,##0.00",
    "int": "0",
    "dkk": "#,##0",
    "text": "@",
}
DATE_FORMATS = {"monthly": "yyyy-mm", "daily": "yyyy-mm-dd"}


@dataclass
class SheetSpec:
    name: str
    df: pd.DataFrame
    frequency: str
    unit: str
    period: str = ""
    source: str = ""
    description: str = ""
    column_units: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    title: str = ""
    subtitle: str = ""
    display_names: dict = field(default_factory=dict)
    table_title: str = ""
    side_df: pd.DataFrame | None = None
    side_title: str = ""
    side_column_units: dict = field(default_factory=dict)
    side_display_names: dict = field(default_factory=dict)
    params: list = field(default_factory=list)


def _formats(df, frequency, unit, column_units):
    date_fmt = DATE_FORMATS.get(frequency)
    fmts = []
    for j, col in enumerate(df.columns):
        if j == 0 and date_fmt and pd.api.types.is_datetime64_any_dtype(df[col]):
            fmts.append(date_fmt)
        elif j == 0:
            fmts.append(FORMATS["int"] if pd.api.types.is_integer_dtype(df[col]) else FORMATS["text"])
        elif col in column_units:
            fmts.append(FORMATS[column_units[col]])
        elif not pd.api.types.is_numeric_dtype(df[col]):
            fmts.append(FORMATS["text"])
        else:
            fmts.append(FORMATS[column_units.get(col, unit)])
    return fmts


def _put_block(ws, df, top, left, fmts, display_names, block_title=""):
    if block_title:
        ws.cell(row=top - 1, column=left, value=block_title).font = FONT_BOLD
    for j, col in enumerate(df.columns):
        c = ws.cell(row=top, column=left + j, value=str(display_names.get(col, col)))
        c.font, c.fill = FONT_BOLD, HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), start=top + 1):
        for j, v in enumerate(row):
            if v is None or v is pd.NaT or (isinstance(v, float) and pd.isna(v)):
                continue
            if isinstance(v, pd.Timestamp):
                v = v.to_pydatetime()
            c = ws.cell(row=i, column=left + j, value=v)
            c.font, c.number_format = FONT, fmts[j]
    return top + len(df)


def _col_width(df, j, display_names):
    col = df.columns[j]
    label = str(display_names.get(col, col))
    width = min(len(label), 18) if len(label) > 18 else len(label)
    width = max(width, 12 if j == 0 else 10)
    if not pd.api.types.is_numeric_dtype(df.iloc[:, j]):
        width = max(width, min(40, int(df.iloc[:, j].astype(str).str.len().max() or 0)))
    return min(width + 2, 45)


def _write_table(ws, spec: SheetSpec) -> None:
    df = spec.df.reset_index(drop=True)
    presentation = bool(spec.title or spec.subtitle or spec.table_title or spec.side_df is not None or spec.params)
    if spec.title:
        ws.cell(row=1, column=1, value=spec.title).font = FONT_TITLE
    if spec.subtitle:
        ws.cell(row=2, column=1, value=spec.subtitle).font = FONT
    col = 1
    for label, value, unit in spec.params:
        ws.cell(row=3, column=col, value=label).font = FONT_BOLD
        c = ws.cell(row=3, column=col + 1, value=value)
        c.font, c.number_format = FONT, FORMATS[unit]
        col += 3
    top = 1
    if presentation:
        top = 5 if (spec.table_title or spec.side_title) else 4

    fmts = _formats(df, spec.frequency, spec.unit, spec.column_units)
    last = _put_block(ws, df, top, 1, fmts, spec.display_names, spec.table_title)

    left_side = None
    if spec.side_df is not None:
        side = spec.side_df.reset_index(drop=True)
        left_side = df.shape[1] + 2
        sfmts = _formats(side, "static", spec.unit, spec.side_column_units)
        last = max(last, _put_block(ws, side, top, left_side, sfmts, spec.side_display_names, spec.side_title))

    if spec.notes:
        r = last + 2
        for line in spec.notes:
            ws.cell(row=r, column=1, value=line).font = FONT
            r += 1

    ws.freeze_panes = ws.cell(row=top + 1, column=2 if not presentation else 1)
    for j in range(df.shape[1]):
        ws.column_dimensions[get_column_letter(j + 1)].width = _col_width(df, j, spec.display_names)
    if left_side:
        ws.column_dimensions[get_column_letter(left_side - 1)].width = 3
        for j in range(side.shape[1]):
            ws.column_dimensions[get_column_letter(left_side + j)].width = _col_width(side, j, spec.side_display_names)
    ws.row_dimensions[top].height = 30 if presentation or df.shape[1] > 8 else 15


def _write_contents(ws, specs) -> None:
    ws.cell(row=1, column=1, value="Reference workbook: speciale-glidepath").font = FONT_TITLE
    ws.cell(row=2, column=1, value="Generated by src/build_data.py; do not edit by hand. Raw inputs are values, "
                                    "calculations are formulas. Analysis = 2000-10 to 2026-08, Training = from 1970.").font = FONT
    headers = ["Sheet", "Period", "Frequency", "Units", "Source CSV", "Description"]
    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=4, column=j, value=h)
        c.font, c.fill = FONT_BOLD, HEADER_FILL
    unit_label = {"pct": "fraction, shown as %", "pct1": "fraction, shown as %", "pp": "percentage points", "level": "index level",
                  "int": "count", "dkk": "DKK", "text": "text"}
    for i, s in enumerate(specs, start=5):
        vals = [s.name, s.period, s.frequency, unit_label.get(s.unit, s.unit), s.source, s.description]
        for j, v in enumerate(vals, start=1):
            ws.cell(row=i, column=j, value=v).font = FONT
    for j, w in enumerate([26, 22, 11, 22, 46, 70], start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"


def write_workbook(path, specs: list[SheetSpec]) -> None:
    names = [s.name for s in specs]
    assert len(set(names)) == len(names), "duplicate sheet names"
    assert all(len(n) <= 31 for n in names), "sheet name over 31 characters"
    wb = Workbook()
    _write_contents(wb.active, specs)
    wb.active.title = "0 Contents"
    for s in specs:
        _write_table(wb.create_sheet(s.name), s)

    wb.properties.creator = "src/build_data.py"

    from openpyxl.workbook.properties import CalcProperties
    wb.calculation = CalcProperties(fullCalcOnLoad=True)
    wb.save(path)


HOURS_PER_MONTH = 160.21


def pension_profile(src: pd.DataFrame, hours_per_month: float = HOURS_PER_MONTH,
                    ages=range(25, 68)) -> pd.DataFrame:
    m = src["Midtpunkt"].to_numpy(float)
    p = src["Pension inkl. ATP pr. standard time"].to_numpy(float)
    ages = list(ages)
    per_hour = [float(p[-1]) if a >= m[-1] else float(pd.Series(p).iloc[0] if a <= m[0] else
                __import__("numpy").interp(a, m, p)) for a in ages]
    out = pd.DataFrame({"age": ages, "per_hour": per_hour})
    out["per_month"] = out["per_hour"] * hours_per_month
    out["per_year"] = out["per_month"] * 12
    out["index_age25"] = out["per_hour"] / out["per_hour"].iloc[0]
    out["cumulative_nominal"] = out["per_year"].cumsum()
    return out


def pension_contributions_spec(src: pd.DataFrame, name: str = "S4 Pension contributions",
                               hours_per_month: float = HOURS_PER_MONTH,
                               source: str = "dst_lons50_pension_2024.csv",
                               notes: list | None = None) -> SheetSpec:
    src = src.reset_index(drop=True)
    ages = list(range(25, 68))
    first, n_src = 6, len(src)
    mid = [float(x) for x in src["Midtpunkt"]]
    rows = []
    for i, a in enumerate(ages):
        r = first + i
        if a >= mid[-1]:
            per_hour = f"=$J${first + n_src - 1}"
        else:
            k = max(j for j in range(n_src - 1) if mid[j] <= a)
            r0, r1 = first + k, first + k + 1
            per_hour = f"=$J${r0}+(A{r}-$I${r0})/($I${r1}-$I${r0})*($J${r1}-$J${r0})"
        rows.append({
            "age": a,
            "per_hour": per_hour,
            "per_month": f"=B{r}*$B$3",
            "per_year": f"=C{r}*12",
            "index_age25": f"=B{r}/$B${first}",
            "cumulative_nominal": f"=SUM($D${first}:D{r})",
        })
    df = pd.DataFrame(rows)
    return SheetSpec(
        name=name, df=df, frequency="static", unit="pp", source=source,
        description="Contributions by age, interpolated from DST five-year bands (formulas)",
        title="Pensionsindbetaling efter alder",
        subtitle=("Kilde: Danmarks Statistik, LONS50, 2024. 'Pension inkl. ATP pr. standard time', "
                  "sektorer i alt. Tal pr. alder er lineaert interpoleret mellem baandenes midtpunkter."),
        params=[("Standardtimer pr. maaned", hours_per_month, "pp")],
        table_title="Profil pr. alder (formler)",
        display_names={"age": "Alder", "per_hour": "Pension pr. standardtime",
                       "per_month": "Pension pr. maaned", "per_year": "Pension pr. aar",
                       "index_age25": "Indeks (25=1)", "cumulative_nominal": "Kumuleret nominelt"},
        column_units={"per_hour": "pp", "per_month": "dkk", "per_year": "dkk",
                      "index_age25": "pp", "cumulative_nominal": "dkk"},
        side_df=src, side_title="DST-kildetal (femaarsbaand)",
        side_column_units={"Midtpunkt": "int", "Pension inkl. ATP pr. standard time": "pp"},
        notes=notes or [],
    )
