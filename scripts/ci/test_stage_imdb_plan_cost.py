import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci.stage_imdb_plan_cost import stage_benchmark


class TestStageIMDBPlanCost(unittest.TestCase):
    def test_failed_download_can_be_retried_without_changing_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            (source / "init").mkdir(parents=True)
            loader = source / "init" / "load.sql"
            url = "https://github.com/duckdb/duckdb-data/releases/download/v1.0/job_title.parquet"
            original = f"INSERT INTO title SELECT * FROM '{url}';\n"
            loader.write_text(original, encoding="utf-8")
            dest = Path(tmp) / "runner's IMDB data"

            failure = subprocess.CalledProcessError(18, "curl")
            with patch("scripts.ci.stage_imdb_plan_cost.subprocess.run", side_effect=failure):
                with self.assertRaises(subprocess.CalledProcessError):
                    stage_benchmark(source, dest)
            self.assertFalse(dest.exists())

            def download(command, check):
                self.assertEqual(command[-1], url)
                self.assertTrue(check)
                Path(command[command.index("--output") + 1]).write_bytes(b"fixture")

            with patch("scripts.ci.stage_imdb_plan_cost.subprocess.run", side_effect=download):
                stage_benchmark(source, dest)
            local = dest / "data" / "job_title.parquet"
            self.assertEqual(local.read_bytes(), b"fixture")
            self.assertEqual(loader.read_text(encoding="utf-8"), original)
            sql = (dest / "init" / "load.sql").read_text(encoding="utf-8")
            self.assertEqual(sql, original.replace(url, local.resolve().as_posix().replace("'", "''")))


if __name__ == "__main__":
    unittest.main()
