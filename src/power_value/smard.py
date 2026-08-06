from __future__ import annotations

import json
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .config import LOCAL_TIMEZONE, SMARD_SERIES, SmardSeries

BASE_URL = "https://www.smard.de/app/chart_data"


class SmardDownloadError(RuntimeError):
    pass


def _get_json(url: str, attempts: int = 4) -> dict:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.5 * (2**attempt))
    raise SmardDownloadError(f"Failed to download {url}: {last_error}")


def _utc_bounds(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    timezone = ZoneInfo(LOCAL_TIMEZONE)
    return (
        pd.Timestamp(start, tz=timezone).tz_convert("UTC"),
        pd.Timestamp(end, tz=timezone).tz_convert("UTC"),
    )


def _index_url(series: SmardSeries) -> str:
    return f"{BASE_URL}/{series.filter_id}/{series.region}/index_hour.json"


def _chunk_url(series: SmardSeries, timestamp_ms: int) -> str:
    stem = f"{series.filter_id}_{series.region}_hour_{timestamp_ms}.json"
    return f"{BASE_URL}/{series.filter_id}/{series.region}/{stem}"


def available_chunks(series: SmardSeries, start: str, end: str) -> list[int]:
    payload = _get_json(_index_url(series))
    timestamps = [int(value) for value in payload.get("timestamps", [])]
    start_utc, end_utc = _utc_bounds(start, end)
    start_ms = int((start_utc - pd.Timedelta(days=8)).timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)
    return [value for value in timestamps if start_ms <= value < end_ms]


def _read_or_fetch_chunk(
    series: SmardSeries,
    timestamp_ms: int,
    cache_dir: Path,
    refresh: bool,
) -> dict:
    series_dir = cache_dir / series.name
    series_dir.mkdir(parents=True, exist_ok=True)
    cache_file = series_dir / f"{timestamp_ms}.json"
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    payload = _get_json(_chunk_url(series, timestamp_ms))
    cache_file.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def download_series(
    series: SmardSeries,
    start: str,
    end: str,
    cache_dir: Path,
    refresh: bool = False,
    workers: int = 6,
) -> tuple[pd.DataFrame, list[dict]]:
    chunks = available_chunks(series, start, end)
    payloads: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_read_or_fetch_chunk, series, ts, cache_dir, refresh): ts for ts in chunks
        }
        for future in as_completed(futures):
            payloads[futures[future]] = future.result()

    rows: list[tuple[int, float | None]] = []
    metadata: list[dict] = []
    for timestamp_ms in sorted(payloads):
        payload = payloads[timestamp_ms]
        rows.extend(payload.get("series", []))
        metadata.append(
            {
                "series": series.name,
                "chunk_timestamp_ms": timestamp_ms,
                **payload.get("meta_data", {}),
            }
        )

    frame = pd.DataFrame(rows, columns=["timestamp_ms", series.name])
    frame = frame.drop_duplicates("timestamp_ms", keep="last")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_ms"], unit="ms", utc=True)
    start_utc, end_utc = _utc_bounds(start, end)
    frame = frame.loc[
        (frame["timestamp_utc"] >= start_utc) & (frame["timestamp_utc"] < end_utc),
        ["timestamp_utc", series.name],
    ]
    return frame.sort_values("timestamp_utc"), metadata


def download_all(
    start: str,
    end: str,
    raw_dir: Path,
    processed_file: Path,
    metadata_file: Path,
    availability_file: Path,
    series_definitions: Iterable[SmardSeries] = SMARD_SERIES,
    refresh: bool = False,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    all_metadata: list[dict] = []
    definitions = tuple(series_definitions)
    for series in definitions:
        print(f"Downloading {series.name} ({series.filter_id}, {series.region})...")
        frame, metadata = download_series(series, start, end, raw_dir, refresh=refresh)
        frames.append(frame.set_index("timestamp_utc"))
        all_metadata.extend(metadata)

    combined = pd.concat(frames, axis=1).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    processed_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(processed_file, compression="gzip", index_label="timestamp_utc")

    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_metadata).to_csv(metadata_file, index=False)
    pd.DataFrame([asdict(series) for series in definitions]).to_csv(availability_file, index=False)
    return combined


def load_processed(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp_utc"], index_col="timestamp_utc")
