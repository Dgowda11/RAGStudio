
"""
Downloads only the manifest, never the source documents.
"""

import logging
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download


REPO_ID = "shiivamchauhan/voltaris-energy-corpus"
MANIFEST_PATH = "_MANIFEST/file_index.parquet"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "data" / "processed"

SUPPORTED_EXTENSIONS = {".csv", ".pdf", ".png", ".jpg", ".jpeg"}

REQUIRED_COLUMNS = {
    "path",
    "filename",
    "ext",
    "size_bytes",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def download_manifest() -> Path:
    """Download the official Parquet manifest only."""

    logger.info("Downloading Voltaris manifest...")

    manifest_file = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=MANIFEST_PATH,
    )

    return Path(manifest_file)


def load_manifest(path: Path) -> pd.DataFrame:
    """Load and validate the manifest."""

    df = pd.read_parquet(path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Manifest is missing columns: {missing_columns}"
        )

    logger.info("Manifest records loaded: %s", len(df))

    return df


def analyze_formats(df: pd.DataFrame) -> None:
    """Display distribution of supported document formats."""

    df = df.copy()

    df["ext"] = df["ext"].fillna("").str.lower()

    supported = df[df["ext"].isin(SUPPORTED_EXTENSIONS)]

    print("\nSUPPORTED FORMAT DISTRIBUTION")
    print("-" * 60)

    summary = (
        supported.groupby("ext")
        .agg(
            file_count=("path", "count"),
            total_size_mb=("size_bytes", lambda x: x.sum() / 1024**2),
            average_size_mb=("size_bytes", lambda x: x.mean() / 1024**2),
        )
        .round(2)
    )

    print(summary)


def export_candidates(df: pd.DataFrame) -> None:
    """Export actual supported file metadata for review."""

    df = df.copy()

    df["ext"] = df["ext"].fillna("").str.lower()

    candidates = df[
        df["ext"].isin(SUPPORTED_EXTENSIONS)
    ].copy()

    candidates["size_mb"] = (
        candidates["size_bytes"] / (1024**2)
    ).round(3)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = REPORT_DIR / "voltaris_file_inventory.csv"

    candidates.to_csv(output_file, index=False)

    logger.info("Inventory saved to: %s", output_file)



def inspect_employee_directory(df: pd.DataFrame) -> None:
    """Inspect the exact employee directory manifest record."""

    target_path = "00_COMPANY_CANON/employee_directory.csv"

    employee = df[
        df["path"].astype(str).str.strip() == target_path
    ]

    if employee.empty:
        logger.error("Employee directory not found in manifest.")
        return

    if len(employee) > 1:
        raise ValueError("Multiple matching employee directory records found.")

    record = employee.iloc[0]

    print("\nEMPLOYEE DIRECTORY — MANIFEST RECORD")
    print("-" * 60)

    for column, value in record.items():
        print(f"{column}: {value}")

    size_mb = record["size_bytes"] / (1024 ** 2)

    print(f"\nFile size: {size_mb:.3f} MB")



def main() -> None:
    """Execute manifest inspection."""

    try:
        manifest_path = download_manifest()

        df = load_manifest(manifest_path)

        analyze_formats(df)

        export_candidates(df)

        inspect_employee_directory(df)

        logger.info("Manifest inspection completed.")

    except Exception:
        logger.exception("Manifest inspection failed.")
        raise


if __name__ == "__main__":
    main()
