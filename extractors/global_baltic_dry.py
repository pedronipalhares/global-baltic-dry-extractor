"""
Global Baltic Dry Index (BDI) extractor.

Pulls the daily Baltic Dry Index from Investing.com's historical-data API.
Investing.com is Cloudflare-fronted, so requests must be made with
``curl_cffi`` impersonating a recent Chrome build. The API returns daily
settlement values published by The Baltic Exchange (typically with a
short delay relative to the live feed, which suffices for this use case).

Source ladder explored before settling on Investing.com:

* ``stooq.com`` daily CSV — now requires a captcha-gated API key.
* Yahoo Finance ``^BDI`` — returns 401 ``unauthorized`` on the v7 download
  endpoint without a valid logged-in cookie.
* MacroMicro chart 45 — Cloudflare interactive challenge that ``curl_cffi``
  alone cannot solve.
* Investing.com ``/api/financialdata/historical/{id}`` — works behind
  ``curl_cffi`` Chrome impersonation with the ``domain-id: www`` header.

Sub-indices (Capesize/Panamax/Supramax/Handysize) are *not* exposed on
Investing.com's free tier (their search API returns no quote matches),
so this extractor covers the BDI composite only.

Output: ``GLOBAL_BALTIC_DRY_DAILY.csv`` with columns ``Date``,
``Index_Name``, ``Value``.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Iterable

import pandas as pd

# Standard extractor import header
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from import_utils import save_dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402

try:
    from curl_cffi.requests import Session as CffiSession
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "curl_cffi is required for global_baltic_dry.py. "
        "Install with `pip install curl_cffi`."
    ) from exc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# Investing.com instrument ids. Only the BDI composite is freely available;
# the structure below leaves room to add sub-indices if Investing exposes
# them in the future.
INDICES: dict[str, int] = {
    "BDI": 940793,  # Baltic Dry Index (composite)
}

API_URL = "https://api.investing.com/api/financialdata/historical/{instrument_id}"
HISTORY_START = "2010-01-01"  # Investing.com retains long history for BDI
DEFAULT_TIMEFRAME = "Daily"


def _ensure_cache_dir() -> Path:
    cache_path = Path(__file__).resolve().parent / "cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def _fetch_index(session: CffiSession, name: str, instrument_id: int) -> pd.DataFrame:
    """Fetch the full historical series for a single instrument."""
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    params = {
        "start-date": HISTORY_START,
        "end-date": end,
        "time-frame": DEFAULT_TIMEFRAME,
        "add-missing-rows": "false",
    }
    headers = {
        "domain-id": "www",
        "referer": "https://www.investing.com/",
        "origin": "https://www.investing.com",
        "accept": "application/json",
    }
    url = API_URL.format(instrument_id=instrument_id)

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = session.get(
                url,
                params=params,
                headers=headers,
                impersonate="chrome120",
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("data", [])
            logger.info("Fetched %d rows for %s", len(rows), name)
            if not rows:
                raise ValueError(f"empty payload for {name}")
            df = pd.DataFrame(rows)
            df["Date"] = pd.to_datetime(df["rowDateTimestamp"]).dt.tz_localize(None).dt.normalize()
            df["Value"] = pd.to_numeric(
                df["last_close"].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            )
            df["Index_Name"] = name
            return (
                df[["Date", "Index_Name", "Value"]]
                .dropna(subset=["Value"])
                .sort_values("Date")
                .reset_index(drop=True)
            )
        except Exception as exc:  # pragma: no cover - network flakes
            last_exc = exc
            wait = 2 ** attempt
            logger.warning(
                "Fetch attempt %d/3 for %s failed: %s; retrying in %ds",
                attempt + 1,
                name,
                exc,
                wait,
            )
            time.sleep(wait)
    raise RuntimeError(f"Could not fetch {name} after 3 attempts") from last_exc


def _collect(indices: Iterable[tuple[str, int]]) -> pd.DataFrame:
    session = CffiSession()
    frames: list[pd.DataFrame] = []
    for name, ident in indices:
        frames.append(_fetch_index(session, name, ident))
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["Index_Name", "Date"]).reset_index(drop=True)
    return out


def run() -> pd.DataFrame:
    with track_run("global_baltic_dry") as stats:
        df = _collect(INDICES.items())
        if df.empty:
            raise RuntimeError("No Baltic Dry data collected")

        save_dataset(df, "GLOBAL_BALTIC_DRY_DAILY.csv")
        logger.info(
            "Saved GLOBAL_BALTIC_DRY_DAILY.csv: %d rows, latest %s",
            len(df),
            df["Date"].max().date(),
        )

        # Best-effort Offline compatibility (no-op shim today; kept for convention).
        long = (
            df.assign(dims=df["Index_Name"].map(lambda n: {"index": n}))
            .rename(columns={"Date": "date", "Value": "value"})[["date", "value", "dims"]]
        )
        result = record_series(long, series_id="GLOBAL_BALTIC_DRY_DAILY", run_id=stats.get("run_id"))
        stats["rows_written"] += result.rows_written
        stats["rows_added"] += result.rows_added
        stats["rows_revised"] += result.rows_revised

        return df


if __name__ == "__main__":
    run()
