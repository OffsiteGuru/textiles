"""Test the program index and its provenance fields in a temporary repository."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parent
REPORTED = {
    "date": "2026-12-23", "halogen_version": "0.23.12", "machine": "Ryzen AI Max+ 395, 128 GB",
    "power_limit_w": 120, "method": "BetterBench quick",
    "prefill": {"prompt_tokens": 16384, "tokens_per_s": 2468.4},
    "decode": {"tokens_per_s": 105.0},
}


class IndexTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "programs/alice/runner"
        self.folder.mkdir(parents=True)
        (self.root / "programs/README.md").write_text("programs\n")
        (self.folder / "llm.loom").write_text("one\n")
        self.write("model.json", {
            "model": {"id": "alice/runner", "name": "Runner 1B"},
            "origins": {"checkpoint": {"repository": "org/base", "revision": "b" * 40}},
            "presets": {"chat": {"execution": {"rows": 4, "max_sessions": 4}}}})
        self.provenance = {
            "schema": 1, "program": "alice/runner", "authors": [{"github": "alice"}],
            "license": "Apache-2.0", "derived_from": [], "third_party_files": [],
            "weights": [{"repository": "alice/packed", "revision": "a" * 40, "license": "MIT"}],
            "loom_version": "0.3.0", "tested_with": "halogen-flash-server 0.23.12"}
        self.git("init", "-q", "-b", "main")
        self.first = self.save()

    def write(self, name, value):
        (self.folder / name).write_text(json.dumps(value))

    def git(self, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                              cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()

    def save(self, **changes):
        self.provenance.update(changes)
        self.write("provenance.json", self.provenance)
        self.git("add", "-A")
        self.git("commit", "-qm", "change")
        return self.git("rev-parse", "HEAD")

    def check(self):
        return subprocess.run(["bash", TOOLS / "check.sh", self.root], capture_output=True, text=True)

    def build(self):
        return subprocess.run(["python3", TOOLS / "build-index.py", self.root],
                              capture_output=True, text=True)

    def program(self):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        index = json.loads(result.stdout)
        self.assertEqual(index["schema"], 1)
        return index["programs"][0]

    def test_lists_program_facts(self):
        row = self.program()
        self.assertEqual(row["id"], "alice/runner")
        self.assertEqual(row["model"], "Runner 1B")
        self.assertEqual(row["checkpoint"], {"repository": "org/base", "revision": "b" * 40})
        self.assertEqual(row["authors"], ["alice"])
        self.assertEqual(row["contributors"], [])
        self.assertEqual(row["max_sessions"], 4)
        self.assertEqual(row["commit"], self.first)
        self.assertIsNone(row["reported"])

    def test_other_folders_do_not_change_the_index(self):
        before = self.build().stdout
        (self.root / "notes.md").write_text("x")
        self.git("add", "-A")
        self.git("commit", "-qm", "notes")
        self.assertEqual(self.build().stdout, before)

    def test_contributors_and_current_speeds(self):
        self.save(contributors=[{"github": "bob"}], reported={"commit": self.first, **REPORTED})
        (self.folder / "README.md").write_text("words")
        self.save()
        self.assertEqual(self.check().returncode, 0, self.check().stdout)
        row = self.program()
        self.assertEqual(row["contributors"], ["bob"])
        self.assertIs(row["reported"]["current"], True)
        self.assertEqual(row["reported"]["decode"]["tokens_per_s"], 105.0)

    def test_speeds_go_out_of_date_with_the_program(self):
        self.save(reported={"commit": self.first, **REPORTED})
        (self.folder / "llm.loom").write_text("two\n")
        self.save()
        self.assertIs(self.program()["reported"]["current"], False)

    def test_unknown_commit_is_refused(self):
        self.save(reported={"commit": "c" * 40, **REPORTED})
        self.assertNotEqual(self.build().returncode, 0)

    def test_check_refuses_bad_fields(self):
        good = {"commit": self.first, **REPORTED}
        without = {k: v for k, v in good.items() if k != "power_limit_w"}
        cases = [
            {"reported": without}, {"reported": {**good, "score": 1}}, {"reported": []},
            {"reported": {**good, "commit": "main"}}, {"reported": {**good, "date": "today"}},
            {"reported": {**good, "decode": {"tokens_per_s": 0}}},
            {"reported": {**good, "decode": {"tokens_per_s": "105"}}},
            {"reported": {**good, "prefill": {"tokens_per_s": 5}}},
            {"reported": {**good, "decode_many": {"streams": 1, "tokens_per_s": 5}}},
            {"contributors": ["bob"]}, {"contributors": [{"github": "bob smith"}]},
            {"contributors": [{"github": "alice"}]},
        ]
        for case in cases:
            with self.subTest(case):
                self.provenance.pop("reported", None)
                self.provenance.pop("contributors", None)
                self.write("provenance.json", {**self.provenance, **case})
                self.assertNotEqual(self.check().returncode, 0)


if __name__ == "__main__":
    unittest.main()
