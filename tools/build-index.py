"""Print the program index as JSON.

Usage: python3 tools/build-index.py [--strict | --strict-since BASE] [repo root]

Reads the committed programs/*/*/model.json and provenance.json. Needs the full
Git history. A speed is current while the program folder has not changed since
the measured commit, apart from README.md and provenance.json. If the measured
commit is not in the history, the speed is not current. --strict refuses it.
--strict-since checks the history only for provenance files changed since BASE.
Every report names the weights it was measured with.
Halogen Arena reads the index, so the values must have the forms checked here.
"""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
strict = parser.add_mutually_exclusive_group()
strict.add_argument("--strict", action="store_true")
strict.add_argument("--strict-since", metavar="BASE")
parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent.parent)
args = parser.parse_args()

HANDLE = r"[A-Za-z0-9-]+"
REPOSITORY = r"[\w.-]+/[\w.-]+"
COMMIT = r"[0-9a-f]{40}"
TEXT = r"\S.*"
SLUG = r"[a-z0-9][a-z0-9-]*"
if args.strict_since is not None and not re.fullmatch(COMMIT, args.strict_since):
    parser.error("BASE must be a full commit id")


def git(*command, ok=(0,)):
    result = subprocess.run(["git", *command], cwd=args.root, capture_output=True, text=True)
    if result.returncode not in ok:
        sys.exit(f"index: git {' '.join(command)}: {result.stderr.strip() or 'failed'}")
    return result


def load(path):
    return json.loads(git("show", f"HEAD:{path}").stdout)


def text(value, name, pattern=TEXT):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"{name} is not valid: {value!r}")
    return value


def whole(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a whole number without a decimal point: {value!r}")
    return value


def pinned(source, name):
    return {"repository": text(source.get("repository"), f"{name}.repository", REPOSITORY),
            "revision": text(source.get("revision"), f"{name}.revision", COMMIT)}


def measured(weights, pins):
    if set(weights) != {"variant", "sources"}:
        raise ValueError("reported.weights must hold variant and sources")
    text(weights["variant"], "reported.weights.variant", SLUG)
    sources = weights["sources"]
    if (not isinstance(sources, list) or not sources
            or any(source not in pins or sources.count(source) > 1 for source in sources)):
        raise ValueError("reported.weights.sources must be distinct pins from weights")


def reported(speeds, folder, pins):
    if speeds is None:
        return None
    measured(speeds["weights"], pins)
    commit = text(speeds["commit"], "reported.commit", COMMIT)
    date.fromisoformat(speeds["date"])
    for name in ("halogen_version", "machine", "method"):
        text(speeds[name], f"reported.{name}")
    whole(speeds["prefill"]["prompt_tokens"], "reported.prefill.prompt_tokens")
    if "decode_many" in speeds:
        whole(speeds["decode_many"]["streams"], "reported.decode_many.streams")
    found = git("merge-base", "--is-ancestor", commit, "HEAD", ok=(0, 1, 128)).returncode == 0
    if not found:
        changed = args.strict_since and git(
            "diff", "--quiet", args.strict_since, "HEAD", "--",
            f"{folder}/provenance.json", ok=(0, 1)).returncode
        if args.strict or changed:
            raise ValueError(f"reported.commit {commit} is not in this branch")
    current = found and git(
        "diff", "--quiet", commit, "HEAD", "--", folder, f":(exclude){folder}/README.md",
        f":(exclude){folder}/provenance.json", ok=(0, 1)).returncode == 0
    return {**speeds, "current": current}


def program(folder):
    card, provenance = load(f"{folder}/model.json"), load(f"{folder}/provenance.json")
    checkpoint = (card.get("origins") or {}).get("checkpoint")
    limits = [preset["execution"]["max_sessions"] for preset in card["presets"].values()
              if (preset.get("execution") or {}).get("max_sessions") is not None]
    weights = [{**pinned(w, "weights"), "license": text(w["license"], "weights.license")}
               for w in provenance["weights"]]
    return {
        "id": provenance["program"],
        "model": text(card["model"].get("name", provenance["program"]), "model.name"),
        "checkpoint": checkpoint and pinned(checkpoint, "origins.checkpoint"),
        "authors": [text(a["github"], "authors.github", HANDLE) for a in provenance["authors"]],
        "contributors": [text(c["github"], "contributors.github", HANDLE)
                         for c in provenance.get("contributors", [])],
        "license": provenance["license"],
        "weights": weights,
        "loom_version": text(provenance["loom_version"], "loom_version"),
        "max_sessions": max((whole(n, "max_sessions") for n in limits), default=None),
        "commit": git("log", "-1", "--format=%H", "--", folder).stdout.strip(),
        "reported": reported(provenance.get("reported"), folder,
                             [pinned(w, "weights") for w in weights]),
    }


programs = []
for path in sorted(git("ls-tree", "-r", "--name-only", "HEAD", "programs").stdout.splitlines()):
    if path.endswith("/model.json") and path.count("/") == 3:
        folder = str(Path(path).parent)
        try:
            programs.append(program(folder))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            sys.exit(f"index: {folder}: {error}")
print(json.dumps({"schema": 1, "programs": programs}, indent=2))
