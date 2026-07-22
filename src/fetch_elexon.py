"""Fetch wind forecasts and outturn from Elexon's keyless Insights API."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import requests

from src.http import PublicDataError, build_session, get_json


BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1"


def _normalise_date(value: str | date | pd.Timestamp) -> date:
    return pd.Timestamp(value).date()


def _dataset(
    name: str,
    params: dict[str, object],
    session: requests.Session | None = None,
) -> pd.DataFrame:
    active_session = session or build_session()
    payload = get_json(
        active_session,
        f"{BASE_URL}/datasets/{name}",
        params={**params, "format": "json"},
    )
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise PublicDataError(f"Elexon {name} response did not contain a data list")
    return pd.DataFrame(rows)


def _date_chunks(start: date, end: date, days: int = 7) -> list[tuple[date, date]]:
    """Split an inclusive date range to satisfy Elexon's seven-day limit."""
    chunks: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=days - 1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def fetch_wind_forecasts(
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch WINDFOR publications needed for a range of delivery dates.

    Publications begin one day before the first delivery day. The downstream
    cleaner selects only the latest forecast available before the N2EX gate.
    """
    start = _normalise_date(start_date)
    end = _normalise_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    publish_start = start - timedelta(days=1)
    publish_end = end - timedelta(days=1)
    active_session = session or build_session()
    frames = [
        _dataset(
            "WINDFOR",
            {
                "publishDateTimeFrom": f"{chunk_start.isoformat()}T00:00:00Z",
                "publishDateTimeTo": f"{chunk_end.isoformat()}T23:59:59Z",
            },
            active_session,
        )
        for chunk_start, chunk_end in _date_chunks(publish_start, publish_end)
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_wind_outturn(
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch half-hourly FUELHH wind outturn for inclusive settlement dates."""
    start = _normalise_date(start_date)
    end = _normalise_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    active_session = session or build_session()
    frames = [
        _dataset(
            "FUELHH",
            {
                "settlementDateFrom": chunk_start.isoformat(),
                "settlementDateTo": chunk_end.isoformat(),
                "fuelType": "WIND",
            },
            active_session,
        )
        for chunk_start, chunk_end in _date_chunks(start, end)
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_demand_outturn(
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch INDO national demand for an inclusive range of product dates."""
    start = _normalise_date(start_date)
    end = _normalise_date(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    # The first product hour starts at 23:00 on the previous local day. Its
    # demand value is published half an hour later, so fetch that date too.
    publish_start = start - timedelta(days=1)
    active_session = session or build_session()
    frames = [
        _dataset(
            "INDO",
            {
                "publishDateTimeFrom": f"{chunk_start.isoformat()}T00:00:00Z",
                "publishDateTimeTo": f"{chunk_end.isoformat()}T23:59:59Z",
            },
            active_session,
        )
        for chunk_start, chunk_end in _date_chunks(publish_start, end)
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
