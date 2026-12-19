"""Select a textiles Loom program and install its prepared weights for Halogen."""

import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NEMO = "Quat3rnion/nemochonk"
LEGACY = "a909b3601fb0acfe103c8e49c1dcc5a907a5197b"


def git_default(*args):
    if (ROOT / ".git").exists():
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True,
                              text=True).stdout.strip()


def catalog(repo, ref, checkout):
    subprocess.run(["git", "clone", "-q", "--depth=1", "--filter=blob:none",
                    "--no-checkout", "--branch", ref, "--", repo, checkout], check=True)
    paths = subprocess.check_output(
        ["git", "-C", checkout, "ls-tree", "-r", "--name-only", "HEAD", "programs"],
        text=True)
    return sorted("/".join(path.split("/")[1:3]) for path in paths.splitlines()
                  if re.fullmatch(r"programs/[\w-][\w.-]*/[\w-][\w.-]*/model\.json", path))


def select(models):
    for i, model in enumerate(models, 1):
        print(f"{i}) {model}")
    while True:
        answer = input("Select a number or User/Model (q to quit): ").strip()
        if answer == "q":
            sys.exit()
        if answer in models:
            return answer
        if answer.isdecimal() and 1 <= int(answer) <= len(models):
            return models[int(answer) - 1]


def weights(card, override):
    preset = card["presets"]["chat"]
    service = card["variants"][preset["variant"]]["services"][preset["service"]]
    params = service["parameters"]["model"]
    if params.get("origin", "@prepared/") != "@prepared/":
        raise ValueError("Expected @prepared/ model parameters")
    if override:
        repo, _, revision = override.partition("@")
    else:
        origin = card["origins"]["prepared"]
        if origin["kind"] != "hf":
            raise ValueError("Expected a Hugging Face prepared origin")
        repo, revision = origin["repository"], origin["revision"]
    if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo) or not re.fullmatch(
            r"[0-9a-f]{40}", revision):
        raise ValueError("Expected prepared weights as User/Repo@40-character-commit")
    if card["model"]["id"] == NEMO and revision == LEGACY:
        raise ValueError("This NemoChonk snapshot needs conversion. Specify --weights "
                         "User/Repo@SHA for the 31-file in-place coalesced layout.")
    paths = [item["path"] for item in params["files"]]
    if not paths or any(not re.fullmatch(r"[\w][\w./-]*", p) or ".." in Path(p).parts
                        for p in paths):
        raise ValueError("Missing or unsafe parameter file paths")
    return repo, revision, paths


def launch(model, dest):
    image = "ghcr.io/peonist-ai/halogen-flash-server"
    tag = ":latest"
    env = ["HALOGEN_CHECKPOINT=/models/package", "HALOGEN_LOOM_PRESET=chat"]
    if model == NEMO:
        tag = "@sha256:2a239d9f167f7e00a8de62c1b05065e11d2b98f41277b990756482cde08136d1"
        env += ["HALOGEN_TOKENIZER=/models/package/tekken", "HALOGEN_LOOM_MODE=token",
                "HALOGEN_LOOM_SAMPLER=0", "HALOGEN_ENABLE_THINKING=0",
                "HALOGEN_TEMPLATE_UNCHECKED=1", "HALOGEN_MAX_TOKENS_DEFAULT=64",
                "HALOGEN_MAX_TOKENS_CAP=128"]
    cmd = ["podman", "run", "--rm", "--device", "/dev/kfd", "--device", "/dev/dri",
           "--group-add", "keep-groups", "--security-opt", "seccomp=unconfined",
           "-p", "127.0.0.1:8731:8731", "-v", f"{dest}:/models/package:ro"]
    for setting in env:
        cmd.extend(["-e", setting])
    return cmd + [image + tag]


def install(checkout, model, args):
    dest = (args.dest / model).resolve()
    if dest.is_relative_to(ROOT) or dest.exists() or ":" in str(dest):
        raise ValueError(f"Choose a new location outside the repository: {dest}")
    folder = f"programs/{model}"
    subprocess.run(["git", "-C", checkout, "restore", "--source=HEAD", "--worktree",
                    "--", folder], check=True)
    src = Path(checkout) / folder
    if any(p.is_symlink() for p in src.rglob("*")):
        raise ValueError("Program links are not supported")
    card = json.loads((src / "model.json").read_text())
    if card["model"]["id"] != model:
        raise ValueError("Card ID does not match program folder")
    override = args.weights
    readme = src / "README.md"
    if not override and readme.is_file():
        # Do not guess from example commands or links to source checkpoints.
        pin = re.search(r"^Prepared weights: (\S+)$", readme.read_text(), re.MULTILINE)
        if pin:
            override = pin[1]
    repo, revision, paths = weights(card, override)
    print(f"{model}: {len(paths)} files from {repo}@{revision}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        package = Path(tmp) / "package"
        shutil.copytree(src, package)
        if any((package / path).exists() for path in paths):
            raise ValueError("Weights conflict with program files")
        subprocess.run(["hf", "download", repo, *paths, "--revision", revision,
                        "--local-dir", package], check=True)
        for path in paths:
            file = package / path
            if not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Missing weight: {path}")
        if override:
            card.setdefault("origins", {})["prepared"] = {
                "kind": "hf", "repository": repo, "revision": revision}
            (package / "model.json").write_text(json.dumps(card, indent=2) + "\n")
        runner = package / "run.sh"
        runner.write_text("#!/bin/sh\nexec " + shlex.join(launch(model, dest)) + "\n")
        runner.chmod(0o755)
        package.rename(dest)
    print("Start Halogen:", shlex.quote(str(dest / "run.sh")), flush=True)
    if args.run:
        subprocess.run([dest / "run.sh"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=git_default("remote", "get-url", "origin")
                        or "https://github.com/peonist-ai/textiles.git")
    parser.add_argument("--ref", default=git_default("branch", "--show-current") or "main",
                        help="textiles branch or tag")
    parser.add_argument("--dest", type=Path, default=Path.home() / "models/textiles")
    parser.add_argument("--list", action="store_true", help="print available User/Model IDs")
    parser.add_argument("model", nargs="?", help="User/Model (default: interactive menu)")
    parser.add_argument("--weights", help="prepared User/Repo@SHA from the program README")
    parser.add_argument("--run", action="store_true", help="start Halogen after installation")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as checkout:
        models = catalog(args.repo, args.ref, checkout)
        if not models:
            parser.error(f"No programs on {args.ref}")
        if args.list:
            for model in models:
                print(model)
            return
        model = args.model or select(models)
        if model not in models:
            parser.error(f"Unknown program: {model}. Use --list.")
        install(checkout, model, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, EOFError) as exc:
        sys.exit(f"Install failed: {exc}")
