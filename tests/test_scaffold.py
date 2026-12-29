import unittest
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]

class ScaffoldTests(unittest.TestCase):
    def test_directories(self):
        for name in ("configs", "datasets", "src/data", "src/models/sam", "src/training", "src/inference", "src/evaluation", "backend", "frontend", "experiments", "artifacts", "scripts", "tests", "docs/decisions", "docs/benchmarks"):
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_dir())

    def test_project_metadata(self):
        with (ROOT / "pyproject.toml").open("rb") as file:
            self.assertEqual(tomllib.load(file)["project"]["name"], "visionlab")

    def test_ignore_rules_present(self):
        rules = (ROOT / ".gitignore").read_text().splitlines()
        for rule in (".venv/", ".env", "/datasets/*", "/artifacts/*", "*.pth"):
            self.assertIn(rule, rules)
