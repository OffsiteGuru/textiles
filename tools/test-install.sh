#!/usr/bin/env bash
set -euo pipefail
script=$(realpath "$(dirname "$0")/install.py")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q -b main repo
mkdir -p repo/programs/User/Model/program
echo source >repo/programs/User/Model/program/main.loom
cat >repo/programs/User/Model/model.json <<'EOF'
{
  "model": {"id":"User/Model", "name":"Example Model"},
  "origins": {
    "prepared":{"kind":"hf","repository":"User/Ready","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    "checkpoint":{"kind":"hf","repository":"User/Source","revision":"1111111111111111111111111111111111111111"}
  },
  "presets":{"chat":{"variant":"native","service":"chat"}},
  "variants":{"native":{"services":{"chat":{"parameters":{"model":{
    "origin":"@prepared/","files":[{"path":"parameter/a.safetensors"}]
  }}}}}}
}
EOF
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm fixture
cli=(python3 "$script" --repo "$tmp/repo" --ref main --dest "$tmp/models")
[[ $("${cli[@]}" --list) == User/Model ]]
export PATH="$tmp:$PATH"
cat >hf <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$*" == "download User/Ready parameter/a.safetensors --revision aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --local-dir $7" ]]
mkdir -p "$7/parameter"
echo weights >"$7/parameter/a.safetensors"
EOF
chmod +x hf
printf '1\n' | "${cli[@]}" >menu
grep -F '1) User/Model' menu
test -f models/User/Model/program/main.loom
test -s models/User/Model/parameter/a.safetensors
grep -F 'HALOGEN_CHECKPOINT=/models/package' models/User/Model/run.sh

# Multi-variant model (stock + abliterated) installs side-by-side and supports interactive & CLI selection.
mkdir -p repo/programs/User/Multi/program
echo source >repo/programs/User/Multi/program/main.loom
cat >repo/programs/User/Multi/model.json <<'EOF'
{
  "model": {"id":"User/Multi", "name":"Multi Model"},
  "origins": {
    "prepared":{"kind":"hf","repository":"User/Multi-Stock","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    "checkpoint":{"kind":"hf","repository":"User/Multi-Source","revision":"1111111111111111111111111111111111111111"},
    "prepared_abliterated":{"kind":"hf","repository":"User/Multi-Abl","revision":"cccccccccccccccccccccccccccccccccccccccc"},
    "checkpoint_abliterated":{"kind":"hf","repository":"User/Multi-Abl-Source","revision":"2222222222222222222222222222222222222222"}
  },
  "presets":{"chat":{"variant":"native","service":"chat"}},
  "variants":{"native":{"services":{"chat":{"parameters":{"model":{
    "origin":"@prepared/","files":[{"path":"parameter/a.safetensors"}]
  }}}}}}
}
EOF
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm 'multi variant'
cat >hf <<'EOF'
#!/usr/bin/env bash
set -eu
echo "$2@$5" >"$PWD/last_hf"
mkdir -p "$7/parameter"
echo weights >"$7/parameter/a.safetensors"
EOF
chmod +x hf
# Default (non-interactive) selects stock into User/Multi
"${cli[@]}" User/Multi --dest multi
grep -Fx 'User/Multi-Stock@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' last_hf
test -s multi/User/Multi/parameter/a.safetensors
# --variant abliterated installs side-by-side into User/Multi-abliterated and rewrites origins
"${cli[@]}" User/Multi --dest multi --variant abliterated
grep -Fx 'User/Multi-Abl@cccccccccccccccccccccccccccccccccccccccc' last_hf
test -s multi/User/Multi-abliterated/parameter/a.safetensors
grep -F 'User/Multi-Abl' multi/User/Multi-abliterated/model.json
grep -F 'Multi Model (abliterated)' multi/User/Multi-abliterated/model.json
# Interactive selection of variant 2 (abliterated)
printf '2\n2\n' | "${cli[@]}" --dest multi-interactive >menu2
grep -F '1=stock (default), 2=abliterated' menu2
test -s multi-interactive/User/Multi-abliterated/parameter/a.safetensors
# Unknown variant fails cleanly
if "${cli[@]}" User/Multi --dest multi-bad --variant bogus 2>verr; then
    exit 1
fi
grep -F "Unknown variant 'bogus'" verr

# A README can supply a replacement prepared pin. Do not publish a partial install.
cat >hf <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$2" == User/New && "$5" == bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb ]]
echo called >"$PWD/called"
EOF
if "${cli[@]}" User/Model --dest incomplete --weights User/New@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb 2>error; then
    exit 1
fi
test -f called
grep -F 'Missing weight: parameter/a.safetensors' error
test ! -e incomplete/User/Model

echo 'Prepared weights: User/New@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb' >repo/programs/User/Model/README.md
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm 'new prepared pin'
cat >>hf <<'EOF'
mkdir -p "$7/parameter"
echo weights >"$7/parameter/a.safetensors"
EOF
cat >podman <<'EOF'
#!/usr/bin/env bash
echo "$*" >invoked
EOF
chmod +x podman
"${cli[@]}" User/Model --dest updated --run
grep -F '127.0.0.1:8731:8731' invoked
grep -F 'User/New' updated/User/Model/model.json

# Image weights must be requested from the same prepared revision as the text model.
python3 - "$script" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
from install import weights
import json
card = json.loads(Path("repo/programs/User/Model/model.json").read_text())
params = card["variants"]["native"]["services"]["chat"]["parameters"]
params["vision"] = {"origin": "@prepared/", "files": [{"path": "parameter/vision.safetensors"}]}
assert weights(card, card["origins"]["prepared"], None)[2] == [
    "parameter/a.safetensors", "parameter/vision.safetensors"]
PY
