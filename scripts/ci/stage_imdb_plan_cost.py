"""Prepare the IMDB plan-cost benchmark with local Parquet inputs for CI."""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def stage_benchmark(source, destination):
    destination = destination.resolve()
    # Publish only a complete benchmark, so a failed download can be retried in the same job.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "benchmark"
        shutil.copytree(source, staged)
        (staged / "data").mkdir()
        loader = staged / "init" / "load.sql"
        sql = loader.read_text(encoding="utf-8")
        # Use the checked-in load script as the manifest, preserving its schema and INSERTs.
        urls = re.findall(
            r"'(https://github\.com/duckdb/duckdb-data/releases/download/[^/'\s]+/job_\w+\.parquet)'", sql
        )
        if not urls:
            raise ValueError(f"No IMDB Parquet fixtures found in {source}")
        retry = Path(__file__).with_name("retry.py")
        for url in dict.fromkeys(urls):
            name = url.rsplit("/", 1)[1]
            print(f"Downloading {name}", flush=True)
            curl = ["curl", "--fail", "--location", "--silent", "--show-error", "--output", str(staged / "data" / name)]
            subprocess.run([sys.executable, str(retry), "--", *curl, url], check=True)
            local = (destination / "data" / name).as_posix().replace("'", "''")
            sql = sql.replace(f"'{url}'", f"'{local}'")
        loader.write_text(sql, encoding="utf-8")
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for the prepared benchmark")
    source = Path(__file__).resolve().parents[2] / "benchmark" / "imdb_plan_cost"
    stage_benchmark(source, parser.parse_args().destination)
