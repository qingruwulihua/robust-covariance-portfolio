"""Data download and parsing for the Fama-French 49 industry portfolios.

The official daily file contains several stacked sections. Only the first
section, "Average Value Weighted Returns -- Daily", is used, exactly as
pre-specified in ``research_protocol.md``. Returns in the source file are in
percent; they are converted to decimals here. Missing values are coded as
-99.99 or -999 in the source and become NaN.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FF49_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "49_Industry_Portfolios_Daily_CSV.zip"
)
MISSING_CODES = (-99.99, -999.0)
VW_SECTION_HEADER = "Average Value Weighted Returns -- Daily"


def download_ff49(destination: str | Path, url: str = FF49_DAILY_URL) -> Path:
    """Download the official Ken French daily 49-industry zip archive."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={"User-Agent": "robust-covariance-portfolio/0.1.0"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    if not zipfile.is_zipfile(io.BytesIO(payload)):
        raise ValueError(f"Downloaded file from {url} is not a zip archive")
    destination.write_bytes(payload)
    return destination


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_ff49_text(text: str) -> pd.DataFrame:
    """Parse the value-weighted daily section of the FF49 CSV text.

    Returns a DataFrame indexed by date with decimal returns. Rows from later
    sections (equal-weighted returns, firm counts, ...) are never read.
    """
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if VW_SECTION_HEADER in line:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Section {VW_SECTION_HEADER!r} not found in FF49 file")

    # The line after the section title holds the column names; its first
    # field is empty (the date column).
    columns = [c.strip() for c in lines[header_idx + 1].split(",")]
    asset_names = [c for c in columns[1:] if c]
    if len(asset_names) != 49:
        raise ValueError(f"Expected 49 industry columns, found {len(asset_names)}")

    records: list[list[str]] = []
    for line in lines[header_idx + 2 :]:
        stripped = line.strip()
        if not stripped:
            break
        first = stripped.split(",", 1)[0].strip()
        if not (len(first) == 8 and first.isdigit()):
            break  # start of the next section
        records.append([field.strip() for field in line.split(",")])

    if not records:
        raise ValueError("No data rows found in the value-weighted section")

    frame = pd.DataFrame(records, columns=["date", *asset_names])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
    for name in asset_names:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame = frame.set_index("date").sort_index()
    frame = frame.replace(list(MISSING_CODES), np.nan)
    # Source returns are in percent.
    return frame / 100.0


def parse_ff49_zip(path: str | Path) -> pd.DataFrame:
    """Parse the value-weighted daily returns from the downloaded zip."""
    with zipfile.ZipFile(path) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected one CSV in archive, found {csv_names}")
        text = archive.read(csv_names[0]).decode("utf-8", errors="replace")
    return parse_ff49_text(text)


def load_returns(
    zip_path: str | Path,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Load decimal daily returns restricted to [start_date, end_date]."""
    returns = parse_ff49_zip(zip_path)
    returns = returns.loc[start_date:end_date]
    if returns.empty:
        raise ValueError(f"No returns between {start_date} and {end_date}")
    if returns.index.has_duplicates:
        raise ValueError("Duplicate dates in return data")
    return returns


def make_synthetic_returns(
    n_days: int = 1500,
    n_assets: int = 49,
    seed: int = 42,
    start_date: str = "2020-01-01",
) -> pd.DataFrame:
    """Generate clearly-labelled SYNTHETIC returns for pipeline demos/tests.

    This is a fallback only, for environments where the official download is
    unreachable. It must never be presented as empirical evidence.
    """
    rng = np.random.default_rng(seed)
    # Random factor structure so covariances are non-trivial.
    loadings = rng.normal(0.0, 0.008, size=(n_assets, 5))
    factor_vol = np.array([0.010, 0.007, 0.005, 0.004, 0.003])
    factors = rng.normal(0.0, 1.0, size=(n_days, 5)) * factor_vol
    idio_vol = rng.uniform(0.006, 0.016, size=n_assets)
    idio = rng.normal(0.0, 1.0, size=(n_days, n_assets)) * idio_vol
    drift = rng.uniform(-0.0002, 0.0006, size=n_assets)
    values = drift + factors @ loadings.T / 0.008 * 0.008 + idio
    index = pd.bdate_range(start_date, periods=n_days)
    columns = [f"SYN{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(values, index=index, columns=columns)
