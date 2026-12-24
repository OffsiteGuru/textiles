#!/usr/bin/env bash
# Checks every program folder against CONTRIBUTING.md. Needs bash and jq.
# Usage: bash tools/check.sh [repo root]   (default: the repo this script is in)
set -u

tools="$(cd "$(dirname "$0")" && pwd)"
root="${1:-${tools%/*}}"
cd "$root" || exit 2
command -v jq >/dev/null || { echo "check: jq is required" >&2; exit 2; }

errors=0
fail() { echo "check: $1: $2"; errors=$((errors + 1)); }

# 1. No weights anywhere in the tree.
while IFS= read -r -d '' f; do
  fail "${f#./}" "weights are never committed; name them by upstream origin in model.json"
done < <(find . -path ./.git -prune -o -type f \( \
  -iname '*.gguf' -o -iname '*.safetensors' -o -iname '*.irpa' -o -iname '*.hgn' \
  -o -iname '*.bin' -o -iname '*.pt' -o -iname '*.pth' -o -iname '*.ckpt' -o -iname '*.onnx' \
  \) -print0)

# 2. No symlinks under programs/ (a link can reach outside the folder).
while IFS= read -r -d '' f; do
  fail "$f" "symlinks are not allowed"
done < <(find programs -type l -print0 2>/dev/null)

# 3. Nothing but README.md directly in programs/; nothing but folders in programs/<author>/;
#    model.json only at programs/<author>/<program>/model.json.
while IFS= read -r -d '' f; do
  [ "$f" = "programs/README.md" ] || fail "$f" "a file must live in programs/<author>/<program>/"
done < <(find programs -mindepth 1 -maxdepth 2 -type f -print0 2>/dev/null)
while IFS= read -r -d '' f; do
  fail "$f" "model.json belongs at programs/<author>/<program>/model.json"
done < <(find programs -mindepth 4 -type f -name model.json -print0 2>/dev/null)

provenance_filter='
def str: type == "string" and length > 0;
def f(k): if type == "object" then .[k] else null end;
def rate: type == "number" and . > 0;
def count(low): type == "number" and . == floor and . >= low;
def only(names): type == "object" and ((keys - names) | length) == 0;
def handle: type == "string" and test("^[A-Za-z0-9-]+$");
def weights_ok($pins):
  only(["variant", "sources"])
  and (.variant | type == "string" and test("\\A[a-z0-9][a-z0-9-]*\\z"))
  and (.sources | type == "array" and length > 0 and length == (unique | length)
       and all(.[]; . as $source | any($pins[]; {repository, revision} == $source)));
def reported_ok($pins):
  only(["commit", "date", "halogen_version", "machine", "power_limit_w", "method", "prefill", "decode", "decode_many", "weights"])
  and (.weights | weights_ok($pins))
  and (.commit | type == "string" and test("^[0-9a-f]{40}$"))
  and (.date | type == "string" and test("^[0-9]{4}-[0-9]{2}-[0-9]{2}$"))
  and (.halogen_version | str) and (.machine | str) and (.method | str) and (.power_limit_w | rate)
  and (.prefill | only(["prompt_tokens", "tokens_per_s"]) and (.prompt_tokens | count(1)) and (.tokens_per_s | rate))
  and (.decode | only(["tokens_per_s"]) and (.tokens_per_s | rate))
  and ((has("decode_many") | not) or
       (.decode_many | only(["streams", "tokens_per_s"]) and (.streams | count(2)) and (.tokens_per_s | rate)));
def allowed: ["Apache-2.0", "Apache-2.0 WITH LLVM-exception", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC"];
if type != "object" then "provenance.json must be a JSON object" else
[
  (if .schema != 1 then "schema must be 1" else empty end),
  (if .program != $id then "program must be \"\($id)\"" else empty end),
  (if .license != "Apache-2.0" then "license must be \"Apache-2.0\"" else empty end),
  (if (.authors | type) != "array" or (.authors | length) == 0 then "authors must list at least one author"
   else (.authors[] | select((f("github") | str) | not) | "each author needs a github handle") end),
  (if has("contributors") | not then empty
   elif (.contributors | type) != "array" then "contributors must be an array"
   elif ([.contributors[] | f("github") | strings | ascii_downcase] | length != (unique | length))
   then "each contributor must appear only once"
   else ([.authors[]? | f("github") | strings | ascii_downcase]) as $authors | .contributors[] | f("github") |
     if handle | not then "each contributor needs a github handle"
     elif ascii_downcase as $c | $authors | index($c) then "\(.) is already an author" else empty end end),
  ([.weights | arrays | .[] | objects]) as $pins |
  (if has("reported") and ((.reported | reported_ok($pins)) | not)
   then "reported does not match the fields in CONTRIBUTING.md" else empty end),
  (if (.derived_from | type) != "array" then "derived_from must be an array (empty for original work)"
   else (.derived_from[] |
     if ((f("source") | str) and (f("revision") | str) and (f("license") | str)) | not
       then "each derived_from entry needs source, revision and license"
     elif (.license as $l | allowed | index($l)) == null
       then "derived_from license \"\(.license)\" is not allowed (see CONTRIBUTING.md rule 2)"
     else empty end) end),
  (if (.weights | type) != "array" then "weights must be an array"
   else (.weights[] |
     if ((f("repository") | str) and (f("revision") | str) and (f("license") | str)) | not
       then "each weights entry needs repository, revision and license"
     elif (.revision | test("^[0-9a-f]{40}$") | not)
       then "weights revision for \(.repository) must be a 40-character commit sha"
     else empty end) end),
  (if (.third_party_files | type) != "array" then "third_party_files must be an array"
   else (.third_party_files[] |
     select(((f("path") | str) and (f("source") | str) and (f("license") | str)) | not) |
     "each third_party_files entry needs path, source and license") end),
  (if (.loom_version | str) | not then "loom_version is required" else empty end),
  (if (.tested_with | str) | not then "tested_with is required" else empty end)
] | unique | .[] end'

# Loom starts with `rows` (default 4) and, without max_sessions, may add rows past what the kernels serve.
# A program must also serve more than one conversation at a time.
session_filter='
def count: type == "number" and . == floor and . >= 1;
if type != "object" or (.presets | type) != "object" or (.presets | length) == 0
  then "presets must hold at least one preset"
else
  (.services // {}) as $services
  | .presets | to_entries[]
  | "preset \"\(.key)\"" as $name
  | if (.value | type) != "object" then "\($name) must be a JSON object"
    elif (.value.service | type) == "string" and (($services[.value.service].kind // "text") != "text") then empty
    elif (.value.execution // {} | type) != "object" then "\($name): execution must be a JSON object"
    else
      (.value.execution // {})
      | (if .max_sessions == null
           then "\($name) must set execution.max_sessions to the most rows the kernels serve"
         elif (.max_sessions | count) | not
           then "\($name): execution.max_sessions must be a whole number"
         elif .max_sessions < 2
           then "\($name): execution.max_sessions must be 2 or more"
         else empty end),
        (if .rows == null then empty
         elif (.rows | count) | not then "\($name): execution.rows must be a whole number"
         elif .rows < 2 then "\($name): execution.rows must be 2 or more"
         else empty end)
    end
end'

# 4. Each program folder.
programs=0
while IFS= read -r -d '' dir; do
  programs=$((programs + 1))
  author=$(basename "$(dirname "$dir")")
  program=$(basename "$dir")
  id="$author/$program"

  printf '%s' "$author" | grep -Eq '^[A-Za-z0-9-]+$' || fail "$dir" "author folder must be a GitHub handle"
  printf '%s' "$program" | grep -Eq '^[a-z0-9][a-z0-9-]*$' || fail "$dir" "program folder must be lowercase letters, digits and hyphens"

  card="$dir/model.json"
  if [ ! -f "$card" ]; then
    fail "$dir" "missing model.json"
  elif ! jq empty "$card" 2>/dev/null; then
    fail "$card" "not valid JSON"
  else
    card_id=$(jq -r 'if type == "object" and (.model | type) == "object" then (.model.id // "") else "" end' "$card")
    [ "$card_id" = "$id" ] || fail "$card" "model.id must be \"$id\" (found \"$card_id\")"
    while IFS= read -r msg; do
      [ -n "$msg" ] && fail "$card" "$msg"
    done < <(jq -r "$session_filter" "$card" 2>/dev/null || echo "presets or services are malformed")
  fi

  prov="$dir/provenance.json"
  if [ ! -f "$prov" ]; then
    fail "$dir" "missing provenance.json"
  elif ! jq empty "$prov" 2>/dev/null; then
    fail "$prov" "not valid JSON"
  else
    while IFS= read -r msg; do
      [ -n "$msg" ] && fail "$prov" "$msg"
    done < <(jq -r --arg id "$id" "$provenance_filter" "$prov")
    while IFS= read -r p; do
      case "$p" in
        /*|..|../*|*/../*|*/..) fail "$prov" "third_party_files path \"$p\" must stay inside the folder" ;;
        *) [ -f "$dir/$p" ] || fail "$prov" "third_party_files path \"$p\" does not exist" ;;
      esac
    done < <(jq -r '(.third_party_files? // []) | if type == "array" then .[] else empty end
                    | if type == "object" then (.path // empty) else empty end
                    | select(type == "string" and length > 0)' "$prov" 2>/dev/null)
  fi
done < <(find programs -mindepth 2 -maxdepth 2 -type d -print0 2>/dev/null)

if [ "$errors" -gt 0 ]; then
  echo "check: FAILED, $errors problem(s) in $programs program(s)"
  exit 1
fi
echo "check: OK, $programs program(s)"
