"""Check the default exported package without a GPU or model weights."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from loom.model import ModelCard


ROOT = Path(__file__).resolve().parents[1]
MEASURED = "876b11ea55a59ff55822b1ec49e00822bbd29f24bef5c53c069a7dcb952f5399"


class PackageTests(unittest.TestCase):
    def test_default_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "nemochonk"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            subprocess.run(args, check=True)
            card = (dest / "model.json").read_text()
            selection = ModelCard.parse(card).select(preset="chat")
            parsed = json.loads(card)
            self.assertEqual(parsed["model"]["id"], "Quat3rnion/nemochonk")
            exec_cfg = parsed["presets"]["chat"]["execution"]
            self.assertEqual(exec_cfg["rows"], 4)
            self.assertEqual(exec_cfg["prefill_capacity"], 4096)
            self.assertEqual(exec_cfg["draft_depth"], 1)
            weights = [p for p in selection.files if p.startswith("parameter/")]
            self.assertEqual(len(weights), 31)
            self.assertNotIn("parameter/ppw2.safetensors", weights)
            for p in selection.files:
                if p not in weights:
                    self.assertTrue((dest / p).is_file(), p)
            self.assertFalse((dest / "parameter").exists())
            for name in ("ATTENTION-LICENSE", "ATTENTION-CREDITS.md"):
                self.assertTrue((dest / name).is_file())
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                self.assertTrue((dest / "tekken" / name).is_file())
            program = (dest / "program/llm.loom").read_bytes()
            self.assertEqual(hashlib.sha256(program).hexdigest(), MEASURED)

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            dest.mkdir()
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(list(dest.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
