"""Check the three measured programs without a GPU or model weights."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from loom.model import ModelCard


ROOT = Path(__file__).resolve().parents[1]
MEASURED = {
    "exact": "6c3f8b8b14722aef750b231120e004af95930aa29c35f2bf02df0f05a82c6bae",
    "wmma": "fede636fdd887096257396c66986fadee64256f4f39e9a347e8e9df2e0f36410",
    "attention": "25fc3d95f2d6e7ed47bb610277ce396e28efac3bd5d28d37c0cc279772955e63",
}


class PackageTests(unittest.TestCase):
    def test_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, digest in MEASURED.items():
                with self.subTest(mode=mode):
                    dest = Path(tmp) / mode
                    args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
                    if mode != "exact":
                        args.append("--experimental-wmma")
                    if mode == "attention":
                        args.append("--experimental-wmma-attention")
                    subprocess.run(args, check=True)
                    card = (dest / "model.json").read_text()
                    selection = ModelCard.parse(card).select(preset="chat")
                    self.assertEqual(json.loads(card)["model"]["id"], "Quat3rnion/nemochonk")
                    weights = [p for p in selection.files if p.startswith("parameter/")]
                    self.assertEqual(len(weights), 31 if mode == "exact" else 32)
                    self.assertEqual("parameter/ppw2.safetensors" in weights, mode != "exact")
                    for p in selection.files:
                        if p not in weights:
                            self.assertTrue((dest / p).is_file(), p)
                    self.assertFalse((dest / "parameter").exists())
                    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                        self.assertTrue((dest / "tekken" / name).is_file())
                    program = (dest / "program/llm.loom").read_bytes()
                    self.assertEqual(hashlib.sha256(program).hexdigest(), digest)

    def test_refuse_implicit_wmma_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            args = [sys.executable, "-B", ROOT / "variants/export.py", dest]
            self.assertNotEqual(subprocess.run(args + ["--experimental-wmma-attention"],
                                               capture_output=True).returncode, 0)
            self.assertFalse(dest.exists())
            dest.mkdir()
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(list(dest.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
