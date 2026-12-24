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
    "weights": {"variant": "stock", "sources": [{"repository": "alice/packed", "revision": "a" * 40}]},
}
# The one report that predates weight pins (textiles PR #13).
LEGACY = {
    "commit": "0146e246a31e1b967b9b9c19e0cfdbee5c52feb5", "date": "2026-12-23",
    "halogen_version": "0.23.12", "machine": "Ryzen AI Max+ 395, 128 GB", "power_limit_w": 120,
    "method": "BetterBench v26.12.2.2 --quick, temperature 0.7 (textiles PR #13)",
    "prefill": {"prompt_tokens": 16384, "tokens_per_s": 2468.4},
    "decode": {"tokens_per_s": 105.0},
    "decode_many": {"streams": 4, "tokens_per_s": 160.6},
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

    def build(self, *args):
        return subprocess.run(["python3", TOOLS / "build-index.py", *args, self.root],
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

    def test_unknown_commit_is_refused_in_a_pull_request_only(self):
        self.save(reported={"commit": "c" * 40, **REPORTED})
        self.assertNotEqual(self.build("--strict").returncode, 0)
        # A squash merge can drop the measured commit. The index must still publish.
        self.assertIs(self.program()["reported"]["current"], False)

    def test_refuses_values_the_arena_cannot_read(self):
        card = json.loads((self.folder / "model.json").read_text())
        checkpoint = card["origins"]["checkpoint"]
        weights = self.provenance["weights"][0]
        speeds = {"commit": self.first, **REPORTED}
        for cards, changes in [
                ({"origins": {"checkpoint": {**checkpoint, "revision": "main"}}}, {}),
                ({"origins": {"checkpoint": {"repository": "org/base"}}}, {}),
                ({"model": {"id": "alice/runner", "name": ""}}, {}),
                ({}, {"authors": [{"github": "Alice Smith"}]}),
                ({}, {"weights": [{**weights, "repository": "https://example.com/a"}]}),
                ({}, {"reported": {**speeds, "date": "2026-02-30"}}),
                ({}, {"reported": {**speeds, "method": "two\nlines"}}),
                ({}, {"reported": {**speeds, "prefill": {"prompt_tokens": 16384.0, "tokens_per_s": 1}}})]:
            with self.subTest(cards=cards, changes=changes):
                self.write("model.json", {**card, **cards})
                original = dict(self.provenance)
                self.save(**changes)
                result = self.build()
                self.assertEqual(result.returncode, 1)
                self.assertIn("alice/runner", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.provenance = original

    def test_accepts_programs_without_text_presets_or_extra_weight_fields(self):
        card = json.loads((self.folder / "model.json").read_text())
        self.write("model.json", {**card, "origins": None, "presets": {"image": {"service": "image"}}})
        self.save(weights=[{**self.provenance["weights"][0], "note": "packed"}])
        row = self.program()
        self.assertIsNone(row["max_sessions"])
        self.assertIsNone(row["checkpoint"])
        self.assertEqual(set(row["weights"][0]), {"repository", "revision", "license"})

    def test_index_keeps_the_measured_weights(self):
        self.save(reported={"commit": self.first, **REPORTED})
        self.assertEqual(self.check().returncode, 0, self.check().stdout)
        self.assertEqual(self.program()["reported"]["weights"], REPORTED["weights"])

    def test_speeds_need_pinned_weights(self):
        good = {"commit": self.first, **REPORTED}
        pin = REPORTED["weights"]["sources"][0]
        bad = [None, [], {}, {"variant": "stock"}, {"sources": [pin]}]
        bad += [{"variant": "stock", "sources": sources} for sources in (
            [], pin, [pin, pin], ["alice/packed"], [{**pin, "license": "MIT"}],
            [{"repository": pin["repository"]}], [{**pin, "revision": "a" * 7}],
            [{**pin, "revision": "d" * 40}], [{**pin, "repository": "alice/other"}],
            [pin, {**pin, "revision": "d" * 40}])]
        bad += [{"variant": variant, "sources": [pin]}
                for variant in ("", "Stock", "-stock", "a b", "stock\n", 1)]
        bad.append({"variant": "stock", "sources": [pin], "note": "x"})
        reports = [{**good, "weights": weights} for weights in bad]
        reports.append({k: v for k, v in good.items() if k != "weights"})
        for speeds in reports:
            with self.subTest(speeds.get("weights", "missing")):
                self.save(reported=speeds)
                self.assertNotEqual(self.check().returncode, 0)
                result = self.build()
                self.assertEqual(result.returncode, 1)
                self.assertIn("alice/runner", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_only_the_exact_legacy_report_may_omit_weights(self):
        self.folder = self.root / "programs/Quat3rnion/nemochonk"
        self.folder.mkdir(parents=True)
        self.write("model.json", {"model": {"id": "Quat3rnion/nemochonk"},
                                  "presets": {"chat": {"execution": {"max_sessions": 4}}}})
        self.save(program="Quat3rnion/nemochonk", reported=LEGACY)
        self.assertEqual(self.check().returncode, 0, self.check().stdout)
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = {row["id"]: row for row in json.loads(result.stdout)["programs"]}
        self.assertEqual(rows["Quat3rnion/nemochonk"]["reported"], {**LEGACY, "current": False})
        for speeds in ({**LEGACY, "decode": {"tokens_per_s": 105.1}},
                       {**LEGACY, "date": "2026-12-24"},
                       {k: v for k, v in LEGACY.items() if k != "decode_many"}):
            with self.subTest(speeds):
                self.save(reported=speeds)
                self.assertNotEqual(self.check().returncode, 0)
                self.assertEqual(self.build().returncode, 1)

    def test_the_legacy_report_of_another_program_is_refused(self):
        self.save(reported=LEGACY)
        self.assertNotEqual(self.check().returncode, 0)
        self.assertEqual(self.build().returncode, 1)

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
