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
MEASURED = "2f7f2b929274a4407629ca0b8550f610b232f6526c00c326ab232b676fe43bad"


class PackageTests(unittest.TestCase):
    def test_default_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "nemochonk"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            subprocess.run(args, check=True)
            card = (dest / "model.json").read_text()
            selection = ModelCard.parse(card).select(preset="chat")
            self.assertEqual(json.loads(card)["model"]["id"], "Quat3rnion/nemochonk")
            weights = [p for p in selection.files if p.startswith("parameter/")]
            self.assertEqual(len(weights), 32)
            self.assertIn("parameter/ppw2.safetensors", weights)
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
