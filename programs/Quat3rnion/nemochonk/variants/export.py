"""Export a weight-free runtime package. Never modify the source package."""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory outside this program")
    parser.add_argument("--experimental-wmma", action="store_true",
                        help="Use WMMA expert prefill. Requires an additional W2 file.")
    parser.add_argument("--experimental-wmma-attention", action="store_true",
                        help="Also use FP16 attention inputs. This can change replies.")
    args = parser.parse_args()
    if args.experimental_wmma_attention and not args.experimental_wmma:
        parser.error("--experimental-wmma-attention requires --experimental-wmma")

    src = Path(__file__).resolve().parents[1]
    dest = args.output.resolve()
    if dest.exists() or dest.is_relative_to(src):
        parser.error("Choose a new directory outside the source package")
    dest.mkdir(parents=True)
    for name in ("model.json", "llm_config.json", "weights.loom", "tokenizer.json",
                 "LOOM-KIT-LICENSE", "ROCM-LOOM-LICENSE", "MISTRAL-LICENSE.md", "provenance.json"):
        shutil.copyfile(src / name, dest / name)
    for name in ("program", "tekken"):
        shutil.copytree(src / name, dest / name)
    if args.experimental_wmma:
        import wmma_prefill
        wmma_prefill.configure(dest, attention=args.experimental_wmma_attention)
    if args.experimental_wmma_attention:
        import wmma_attention
        wmma_attention.configure(dest)
        for name in ("LICENSE", "CREDITS.md"):
            shutil.copyfile(src / "variants/wmma_attention_src" / name, dest / ("ATTENTION-" + name))


if __name__ == "__main__":
    main()
