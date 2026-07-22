"""Fetch the public OGL GB Intermittent Market Reference Price (IMRP)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from io import BytesIO
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.http import PublicDataError, build_session, get_json


PACKAGE_URL = "https://dp.lowcarboncontracts.uk/api/3/action/package_show"
DATASET_ID = "imrp-actuals"
LONDON = ZoneInfo("Europe/London")


def _normalise_date(value: str | date | pd.Timestamp) -> date:
    return pd.Timestamp(value).date()


def _resolve_csv(session: requests.Session) -> tuple[str, str | None]:
    metadata = get_json(session, PACKAGE_URL, params={"id": DATASET_ID})
    if not metadata.get("success") or not isinstance(metadata.get("result"), dict):
        raise PublicDataError("LCCC returned invalid IMRP package metadata")
    resources = metadata["result"].get("resources", [])
    for resource in resources:
        name = str(resource.get("name", "")).lower()
        if resource.get("format") == "CSV" and "definition" not in name:
            return str(resource["url"]), resource.get("last_modified")
    raise PublicDataError("LCCC IMRP package did not contain its expected CSV")


def _delivery_starts_utc(delivery_day: date, periods: int) -> pd.DatetimeIndex:
    """Map an IMRP product day to its UTC interval starts."""
    local_start = pd.Timestamp(
        datetime.combine(delivery_day - timedelta(days=1), time(23), tzinfo=LONDON)
    )
    return pd.date_range(local_start, periods=periods, freq="h").tz_convert("UTC")


def fetch_imrp_prices(
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Return hourly GB day-ahead IMRP prices in the common raw-price schema.

    IMRP is the volume-weighted reference across the eligible GB day-ahead
    indices (including Nord Pool and EPEX), published under the OGL.
    """
    start = _normalise_date(start_date)
    end = _normalise_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    active_session = session or build_session()
    csv_url, last_modified = _resolve_csv(active_session)
    try:
        response = active_session.get(csv_url, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise PublicDataError(f"Could not download LCCC IMRP CSV: {exc}") from exc

    raw = pd.read_csv(BytesIO(response.content))
    expected = {"IMRP_Date", "Settlement_Period", "IMRP_Amount"}
    missing = expected.difference(raw.columns)
    if missing:
        raise PublicDataError(
            f"LCCC IMRP CSV is missing columns: {', '.join(sorted(missing))}"
        )
    raw["market_delivery_date"] = pd.to_datetime(
        raw["IMRP_Date"], errors="coerce"
    ).dt.date
    raw["Settlement_Period"] = pd.to_numeric(
        raw["Settlement_Period"], errors="coerce"
    )
    raw["price_gbp_mwh"] = pd.to_numeric(raw["IMRP_Amount"], errors="coerce")
    raw = raw[
        raw["market_delivery_date"].between(start, end)
    ].dropna(subset=["market_delivery_date", "Settlement_Period", "price_gbp_mwh"])
    raw = raw.sort_values(["market_delivery_date", "Settlement_Period"])
    if raw.empty:
        raise PublicDataError(
            f"LCCC IMRP contains no prices from {start.isoformat()} to {end.isoformat()}"
        )

    frames: list[pd.DataFrame] = []
    for delivery_day, group in raw.groupby("market_delivery_date", sort=True):
        group = group.copy().reset_index(drop=True)
        periods = group["Settlement_Period"].astype(int).tolist()
        if periods != list(range(1, len(group) + 1)):
            raise PublicDataError(
                f"LCCC IMRP periods are incomplete for {delivery_day.isoformat()}"
            )
        # The labelled product day starts at 23:00 GB time the previous day.
        # date_range advances in absolute hours and therefore emits 23/25 rows
        # correctly across the GB daylight-saving transitions.
        starts = _delivery_starts_utc(delivery_day, len(group))
        group["delivery_start_utc"] = starts
        group["delivery_end_utc"] = starts + pd.Timedelta(hours=1)
        frames.append(group)

    result = pd.concat(frames, ignore_index=True)
    result["price_updated_at_utc"] = last_modified
    result["price_source"] = "LCCC GB IMRP (weighted EPEX/Nord Pool day-ahead indices)"
    return result[
        [
            "market_delivery_date",
            "delivery_start_utc",
            "delivery_end_utc",
            "price_gbp_mwh",
            "price_updated_at_utc",
            "price_source",
        ]
    ]
