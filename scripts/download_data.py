from __future__ import annotations

import argparse

from power_value.config import DATA_END, DATA_START, PROJECT_ROOT
from power_value.smard import download_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explicitly replace the fixed input snapshot with the latest SMARD download."
    )
    parser.add_argument("--refresh", action="store_true", help="Ignore the local raw-data cache.")
    args = parser.parse_args()
    output = PROJECT_ROOT / "output/download_audit"
    download_all(
        DATA_START,
        DATA_END,
        PROJECT_ROOT / "data/raw/smard",
        PROJECT_ROOT / "data/snapshot/smard_hourly_2021_2024.csv.gz",
        output / "smard_chunk_metadata.csv",
        output / "data_availability.csv",
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
