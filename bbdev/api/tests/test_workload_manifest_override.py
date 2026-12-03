import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.workload_manifest import resolve_workload_toml


class WorkloadManifestTest(unittest.TestCase):
    def test_explicit_manifest_resolves_against_repository(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "cube.toml"
            manifest.write_text('[workloads]\ntests = ["cube-baremetal"]\n')
            for value in ("cube.toml", str(manifest)):
                with self.subTest(value=value):
                    self.assertEqual(
                        resolve_workload_toml(
                            "toy",
                            "bemu",
                            "bare-tests",
                            directory,
                            selection="device/toy/ToyCubeConfig",
                            workload_toml=value,
                        ),
                        str(manifest),
                    )

    def test_missing_explicit_manifest_fails(self):
        with TemporaryDirectory() as directory, self.assertRaisesRegex(
            ValueError, "does not exist"
        ):
            resolve_workload_toml(
                "toy",
                "bemu",
                "bare-tests",
                directory,
                selection="device/toy/ToyCubeConfig",
                workload_toml="missing.toml",
            )

    def test_empty_or_nonstring_explicit_manifest_fails(self):
        for value in ("", " ", True):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "nonempty path"
            ):
                resolve_workload_toml(
                    "toy",
                    "bemu",
                    "bare-tests",
                    "/tmp",
                    selection="device/toy/ToyCubeConfig",
                    workload_toml=value,
                )

    def test_default_manifest_selection_is_preserved(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "workloads-bare.toml"
            manifest.write_text("[workloads]\ntests = []\n")
            with patch(
                "utils.workload_manifest.design_regression_dir",
                return_value=Path(directory),
            ):
                self.assertEqual(
                    resolve_workload_toml(
                        "toy",
                        "bemu",
                        "bare-tests",
                        directory,
                        selection="device/toy/ToyDefaultConfig",
                    ),
                    str(manifest),
                )


if __name__ == "__main__":
    unittest.main()
