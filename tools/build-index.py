"""Print the program index as JSON. Usage: python3 tools/build-index.py [repo root]

Reads the committed programs/*/*/model.json and provenance.json. Needs the full
Git history. A speed is current while the program folder has not changed since
the measured commit, apart from README.md and provenance.json.
"""
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)


def git(*args, ok=(0,)):
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if result.returncode not in ok:
        sys.exit(f"index: git {' '.join(args)}: {result.stderr.strip() or 'failed'}")
    return result


def load(path):
    return json.loads(git("show", f"HEAD:{path}").stdout)


def reported(speeds, folder):
    if speeds is None:
        return None
    commit = speeds["commit"]
    git("merge-base", "--is-ancestor", commit, "HEAD")
    changed = git("diff", "--quiet", commit, "HEAD", "--", folder, f":(exclude){folder}/README.md",
                  f":(exclude){folder}/provenance.json", ok=(0, 1)).returncode
    return {**speeds, "current": not changed}


def program(folder):
    card, provenance = load(f"{folder}/model.json"), load(f"{folder}/provenance.json")
    checkpoint = card.get("origins", {}).get("checkpoint")
    limits = [preset["execution"]["max_sessions"] for preset in card["presets"].values()
              if "max_sessions" in preset.get("execution", {})]
    return {
        "id": provenance["program"],
        "model": card["model"].get("name", provenance["program"]),
        "checkpoint": checkpoint and {k: checkpoint[k] for k in ("repository", "revision")},
        "authors": [a["github"] for a in provenance["authors"]],
        "contributors": [c["github"] for c in provenance.get("contributors", [])],
        "license": provenance["license"],
        "weights": provenance["weights"],
        "loom_version": provenance["loom_version"],
        "max_sessions": max(limits, default=None),
        "commit": git("log", "-1", "--format=%H", "--", folder).stdout.strip(),
        "reported": reported(provenance.get("reported"), folder),
    }


cards = git("ls-tree", "-r", "--name-only", "HEAD", "programs").stdout.splitlines()
folders = sorted(str(Path(p).parent) for p in cards
                 if p.endswith("/model.json") and p.count("/") == 3)
print(json.dumps({"schema": 1, "programs": [program(f) for f in folders]}, indent=2))
