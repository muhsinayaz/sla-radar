"""Read XES event logs (the IEEE format used by process mining tools) without extra
dependencies. Plain ``.xes`` and gzipped ``.xes.gz`` files are supported."""

from __future__ import annotations

import gzip
from pathlib import Path
from xml.etree.ElementTree import iterparse

import pandas as pd

from sla_radar.eventlog import ACTIVITY, CASE, RESOURCE, TIME

STANDARD = {"concept:name": ACTIVITY, "time:timestamp": TIME, "org:resource": RESOURCE}
LIFECYCLE = "lifecycle:transition"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _attributes(element) -> dict[str, str]:
    """Direct key/value children of a trace or event (nested attributes are ignored)."""
    out = {}
    for child in element:
        key = child.get("key")
        if key is not None and _local(child.tag) in {"string", "date", "int", "float", "boolean"}:
            out[key] = child.get("value")
    return out


def read_xes(path: str | Path) -> pd.DataFrame:
    """Return one row per event with the standard column names.

    Trace attributes become case columns. If the log records several lifecycle
    transitions per activity (start, complete, ...), the transition is appended to the
    activity name so that each row is still one completed step.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict] = []
    with opener(path, "rb") as fh:
        for _, el in iterparse(fh, events=("end",)):
            if _local(el.tag) != "trace":
                continue
            trace = _attributes(el)
            case_id = trace.pop("concept:name", None) or f"trace-{len(rows)}"
            case_attrs = {f"case:{k}": v for k, v in trace.items()}
            for ev in el:
                if _local(ev.tag) != "event":
                    continue
                row = {CASE: case_id, **case_attrs}
                for key, value in _attributes(ev).items():
                    row[STANDARD.get(key, key)] = value
                rows.append(row)
            el.clear()
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No events found in {path}")
    for col in (ACTIVITY, TIME):
        if col not in df.columns:
            raise ValueError(f"XES events have no {col} attribute")
    if LIFECYCLE in df.columns:
        if df[LIFECYCLE].nunique() > 1:
            df[ACTIVITY] = df[ACTIVITY] + " (" + df[LIFECYCLE].str.lower() + ")"
        df = df.drop(columns=LIFECYCLE)
    df[TIME] = pd.to_datetime(df[TIME], utc=True, format="ISO8601")
    # Numeric attributes arrive as text.
    for col in df.columns.difference([CASE, ACTIVITY, TIME, RESOURCE]):
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df
