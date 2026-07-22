"""Fetch recent N2EX day-ahead prices from Nord Pool's public Data Portal."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
import time

import pandas as pd
import requests

from src.http import PublicDataError, build_session, get_json


PUBLIC_PORTAL_URL = "https://dataportal-api.nordpoolgroup.com/api/DayAheadPrices"


def _normalise_date(value: str | date | pd.Timestamp) -> date:
    return pd.Timestamp(value).date()


def fetch_n2ex_day(
    delivery_date: str | date | pd.Timestamp,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch one GB N2EX hourly delivery curve in GBP/MWh."""
    requested_date = _normalise_date(delivery_date)
    active_session = session or build_session()
    payload = get_json(
        active_session,
        PUBLIC_PORTAL_URL,
        params={
            "date": requested_date.isoformat(),
            "market": "N2EX_DayAhead",
            "deliveryArea": "UK",
            "currency": "GBP",
        },
    )

    entries = payload.get("multiAreaEntries")
    if not isinstance(entries, list) or not entries:
        raise PublicDataError(
            f"Nord Pool returned no N2EX prices for {requested_date.isoformat()}"
        )

    records: list[dict[str, object]] = []
    for entry in entries:
        per_area = entry.get("entryPerArea", {})
        price = per_area.get("UK") if isinstance(per_area, dict) else None
        if price is None:
            continue
        records.append(
            {
                "market_delivery_date": requested_date.isoformat(),
                "delivery_start_utc": entry.get("deliveryStart"),
                "delivery_end_utc": entry.get("deliveryEnd"),
                "price_gbp_mwh": price,
                "price_updated_at_utc": payload.get("updatedAt"),
                "price_source": "Nord Pool N2EX Day-Ahead public Data Portal",
            }
        )

    frame = pd.DataFrame(records)
    if frame.empty:
        raise PublicDataError(
            f"Nord Pool returned no GB price entries for {requested_date.isoformat()}"
        )
    return frame


def fetch_n2ex_prices(
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    *,
    session: requests.Session | None = None,
    pause_seconds: float = 0.2,
    progress: Callable[[int, int, date], None] | None = None,
) -> pd.DataFrame:
    """Fetch an inclusive delivery-date range, one request per day."""
    start = _normalise_date(start_date)
    end = _normalise_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    dates = [item.date() for item in pd.date_range(start, end, freq="D")]
    active_session = session or build_session()
    frames: list[pd.DataFrame] = []
    for index, delivery_day in enumerate(dates, start=1):
        frames.append(fetch_n2ex_day(delivery_day, session=active_session))
        if progress:
            progress(index, len(dates), delivery_day)
        if pause_seconds and index < len(dates):
            time.sleep(pause_seconds)

    return pd.concat(frames, ignore_index=True)
