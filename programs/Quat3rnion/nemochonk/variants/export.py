"""Export a weight-free runtime package. Never modify the source package."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory outside this program")
    parser.add_argument("--variant", choices=("stock", "abliterated"), default="stock")
    args = parser.parse_args()

    src = Path(__file__).resolve().parents[1]
    dest = args.output.resolve()
    if dest.exists() or dest.is_relative_to(src):
        parser.error("Choose a new directory outside the source package")
    dest.mkdir(parents=True)
    for name in ("model.json", "llm_config.json", "weights.loom", "tokenizer.json",
                 "LOOM-KIT-LICENSE", "ROCM-LOOM-LICENSE", "MISTRAL-LICENSE.md", "provenance.json"):
        shutil.copyfile(src / name, dest / name)
    for name in ("LICENSE", "CREDITS.md"):
        shutil.copyfile(src / "variants/wmma_attention_src" / name, dest / ("ATTENTION-" + name))
    for name in ("program", "tekken"):
        shutil.copytree(src / name, dest / name)
    card_path = dest / "model.json"
    card = json.loads(card_path.read_text())
    origins = card["origins"]
    # The standard source export never references the optional DFlash2 tensors.
    origins.pop("dflash", None)
    if args.variant == "abliterated":
        card["model"]["name"] += " (abliterated)"
    for key in ("prepared", "checkpoint"):
        edited = origins.pop(key + "_abliterated")
        if args.variant == "abliterated":
            origins[key] = edited
    card_path.write_text(json.dumps(card, indent=2) + "\n")


if __name__ == "__main__":
    main()
