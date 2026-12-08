"""
Inspect the downloaded Employee Directory CSV.

Read-only: verifies integrity against the Hugging Face blob ID,
then reports the real schema. Does not transform or save data.
"""

import hashlib
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = (
    PROJECT_ROOT / "data" / "raw" / "csv"
    / "00_COMPANY_CANON" / "employee_directory.csv"
)

# Values verified from the Hugging Face API at commit e41f9ab8...
EXPECTED_SIZE_BYTES = 448_718
EXPECTED_GIT_BLOB_SHA1 = "98bd8fe7dadcc9c7e41408d418d80ed059f5ee5c"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def git_blob_sha1(path: Path) -> str:
    """Compute the Git blob SHA-1 (same algorithm Hugging Face reports as 'oid')."""
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def verify_file(path: Path) -> None:
    """Fail loudly if the file is missing, truncated, or altered."""
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    size = path.stat().st_size
    if size != EXPECTED_SIZE_BYTES:
        raise ValueError(f"Size mismatch: {size} != {EXPECTED_SIZE_BYTES}")

    digest = git_blob_sha1(path)
    if digest != EXPECTED_GIT_BLOB_SHA1:
        raise ValueError(f"Checksum mismatch: {digest}")

    logger.info("Integrity verified (%s bytes, blob %s)", size, digest[:12])


def inspect_raw_header(path: Path, n_lines: int = 3) -> None:
    """Show raw bytes/lines before pandas interprets anything."""
    has_bom = path.read_bytes()[:3] == b"\xef\xbb\xbf"
    print(f"\nUTF-8 BOM present: {has_bom}")
    print("\nRAW FIRST LINES")
    print("-" * 60)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for _ in range(n_lines):
            print(repr(handle.readline()))


def load_as_strings(path: Path) -> pd.DataFrame:
    """Load without type coercion or NA guessing, to see the data as-is."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )


def profile(df: pd.DataFrame, inferred: pd.DataFrame) -> None:
    """Print shape, columns, missing values, uniqueness and candidate keys."""
    print(f"\nSHAPE: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\nCOLUMN PROFILE")
    print("-" * 60)
    stripped = df.apply(lambda col: col.str.strip())
    summary = pd.DataFrame({
        "column_repr": [repr(c) for c in df.columns],
        "inferred_dtype": inferred.dtypes.astype(str).values,
        "empty": (stripped == "").sum().values,
        "unique": df.nunique().values,
        "sample": [df[c].iloc[0] if len(df) else "" for c in df.columns],
    }, index=df.columns)
    print(summary.to_string())

    print(f"\nFully duplicated rows: {df.duplicated().sum()}")

    candidate_keys = [
        c for c in df.columns
        if df[c].nunique() == len(df) and (stripped[c] != "").all()
    ]
    print(f"Candidate key columns (unique, never empty): {candidate_keys}")

    print("\nFIRST 5 ROWS")
    print("-" * 60)
    print(df.head().to_string())


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 40)

    try:
        verify_file(CSV_PATH)
        inspect_raw_header(CSV_PATH)
        df = load_as_strings(CSV_PATH)
        inferred = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
        profile(df, inferred)
        logger.info("Employee directory inspection completed.")
    except Exception:
        logger.exception("Employee directory inspection failed.")
        raise


if __name__ == "__main__":
    main()