"""Export a weight-free runtime package. Never modify the source package."""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory outside this program")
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


if __name__ == "__main__":
    main()
