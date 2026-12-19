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
  "model": {"id":"User/Model"},
  "origins": {"prepared":{"kind":"hf","repository":"User/Ready","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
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
