"""Select timestamped observations before aggregating local-clock lags."""

from datetime import timedelta

import numpy as np
import pandas as pd


def read_releases(path, value):
    records = pd.read_csv(path).rename(columns={
        "startTime": "delivery_start_utc", "publishTime": "published_at_utc"
    })
    keys = ["delivery_start_utc", "published_at_utc"]
    records = records[keys + [value]].drop_duplicates()
    for key in keys:
        if not records[key].str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False).all():
            raise ValueError(f"Missing timezone or timestamp in {key}")
        records[key] = pd.to_datetime(records[key], format="ISO8601", utc=True)
    if records.duplicated(keys).any() or not np.isfinite(records[value]).all():
        raise ValueError(f"Ambiguous or invalid {value} releases")
    return records.sort_values("published_at_utc")


def as_of(intervals, cutoffs, releases, value):
    queries = pd.DataFrame({"delivery_start_utc": intervals, "cutoff": cutoffs})
    queries["cutoff"] = queries["cutoff"].astype(releases.published_at_utc.dtype)
    result = pd.merge_asof(
        queries.reset_index(drop=True).assign(position=np.arange(len(queries))).sort_values("cutoff"),
        releases, by="delivery_start_utc", left_on="cutoff", right_on="published_at_utc",
        direction="backward",
    ).sort_values("position")
    result.index = intervals.index
    return result[[value, "published_at_utc"]]


def lag_source(base, releases, days, gate):
    """Each source interval serves one future market day for a given lag."""
    demand = days == 2
    value = "demand" if demand else "price_gbp_mwh"
    dates = base.market_delivery_date + timedelta(days=days)
    needed = dates <= base.market_delivery_date.max()
    cutoffs = dates.map(gate)
    starts = base.delivery_start_utc
    selected = as_of(starts, cutoffs, releases, value)
    if demand:
        second = as_of(starts + pd.Timedelta(minutes=30), cutoffs, releases, value)
        selected[value] = (selected[value] + second[value]) / 2000
        selected["published_at_utc"] = pd.concat(
            [selected.published_at_utc, second.published_at_utc], axis=1
        ).max(axis=1)
    if selected.loc[needed, value].isna().any():
        raise ValueError(f"Missing {value} release by gate for {days}-day lag")
    # Unused trailing days have no corresponding target in the snapshot.
    return selected.loc[needed]
