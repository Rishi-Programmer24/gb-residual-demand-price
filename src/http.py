"""Small HTTP helpers shared by the public-data clients."""

from __future__ import annotations

from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DEFAULT_TIMEOUT_SECONDS = 90


class PublicDataError(RuntimeError):
    """Raised when a public upstream cannot serve the requested data."""


def build_session() -> requests.Session:
    """Create a session that retries temporary upstream errors."""
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json",
            "User-Agent": "gb-power-wind-dashboard/1.0 (educational analysis)",
        }
    )
    session.mount("https://", adapter)
    return session


def get_json(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any],
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch and validate a JSON object, adding useful upstream context."""
    try:
        response = session.get(url, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise PublicDataError(f"Could not reach {url}: {exc}") from exc

    if response.status_code == 401:
        raise PublicDataError(
            f"{url} returned 401 for the requested date. The public portal exposes "
            "only a recent rolling window; choose a more recent start date."
        )
    try:
        response.raise_for_status()
    except requests.RequestException as exc:
        detail = response.text[:300].strip()
        raise PublicDataError(
            f"{url} returned HTTP {response.status_code}: {detail or exc}"
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise PublicDataError(f"{url} returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise PublicDataError(f"{url} returned an unexpected response shape")
    return payload
