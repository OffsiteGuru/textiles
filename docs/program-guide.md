# Setting up a program that works on halogen

A Loom package can pass `tools/check.sh`, answer a first prompt, and still fail
under real use: the server exits when a fifth client joins, tool calls arrive as
plain text, or every reply is greedy. This page lists what to set up so that
does not happen. Most of it comes from problems found in published packages.

It covers text (chat) programs for Loom 0.3.0, the version in the current
halogen image. Loom 0.4.0 plans to
[replace the interfaces between services and programs](https://github.com/ROCm/hrx-system/issues/3927),
so a package may need porting for it.

## Start from something that works

Do not write a package from an empty folder. Start from one of these:

- **A generated package.** [loom-skills](https://github.com/loom-fun/loom-skills)
  (MIT) builds a complete package from a GGUF, with chat, tools, reasoning and
  kernel tests. This is the shortest route for a model family it supports.
- **Loom's own example.** The
  [publication template](https://github.com/ROCm/hrx-system/tree/v0.3.0/loom/docs/examples/serving/model-publication)
  is a tiny model that runs on a CPU. The link is to the 0.3.0 version.
- **A program in this repository.** Credit it in `derived_from`.

Then copy the files from [`template/`](../template) and fill them in. The
template holds the card, the chat settings, the provenance and a README. It
holds no program code, so it does not run by itself.

## The folder

```
programs/<author>/<program>/
  model.json         the card: files, weights, presets
  llm_config.json    the package's chat description
  tokenizer.json     must be here, beside model.json
  weights.loom       how checkpoint tensors map to the program's
  program/
    prepare.loom     loads weights, declares stages
    control.loom     chat format, tools, reasoning, sampling options
    storage.loom     sizes of the cache and per-conversation state
    service.loom     the exported entry points
    llm.loom         the kernels
  provenance.json
  README.md
```

The names under `program/` are what generated packages use. Keep them. The
folder is mounted read-only.

## model.json

- **Name the main preset `chat`.** `tools/install.py` starts that one.
- **Ship one preset if you can.** Loom has no default preset. With two or more,
  the server does not start until the user sets `HALOGEN_LOOM_PRESET`. If you
  need several, say so in your README.
- **Match `services.chat.version` to your entry points.** `service.loom` exports
  `text_prepare_v1` or `text_prepare_v2`, and so on. halogen runs both. The
  template says 2; many generated packages use 1.
- **Set `rows` to 2 or more,** so that clients do not have to take turns.
- **Set `max_sessions`, also 2 or more.** `rows` is only the starting size.
  Without `max_sessions`, Loom can add rows as clients arrive. If your kernels
  handle at most four rows, the fifth client can end the server for everyone.
  Set it to the largest row count your kernels support. `HALOGEN_KV_SLOTS`
  replaces your value, so also give the limit in your README.
- **Set `context_capacity` to what you tested.**
- **Pin weights by commit.** `origins.prepared.revision` is a full 40-character
  commit ID, never a branch.
- **List every weight file under `model` or `vision`.** The installer downloads
  only those two parameter groups, from `@prepared/`. Put a drafter's weights in
  `model`. The files must be ready to load: halogen does not convert them.
- **Leave out fields Loom does not know.** An unknown field stops the start. For
  your own notes, use a name that starts with `x-`. That does not work inside
  `execution`.

## llm_config.json

This is the chat description that loom-skills writes. With it, halogen uses your
package's own chat path (see `HALOGEN_LOOM_MODE` on halogen's
[Loom page](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/loom.md)).
The template's zeros are placeholders: replace them with your model's values.

| Field | What it holds |
| --- | --- |
| `eos_id`, `extra_eos_ids` | Token IDs that end a reply |
| `vocab` | Vocabulary size |
| `chat.call_format` | The tool-call format your program parses, or `none` |
| `chat.thinking` | `never`, `toggle` or `always` |
| `chat.think_end` | For a model that reasons: the marker that ends reasoning, exactly one token |

Fill in every field that applies. With `call_format` set to `none`, requests with
`tools` are refused.

These fields describe your program. They do not add a feature to it: if
`call_format` names a format, `control.loom` must render and parse it.
Reasoning levels come from the program itself, so list only the levels the
model was trained on.

## Tokenizer

- **Markers your program parses must not be special.** Set `"special": false`
  for tool-call and reasoning markers in `tokenizer.json`. Special tokens are
  dropped from decoded text, so the parser never sees them and the call reaches
  the user as text.
- **Loom's regex engine has limits.** Positive lookahead, `(?=...)`, is not
  supported. Negative lookahead takes only one character or a shorthand such as
  `\S`, at the end of a branch. If you simplify a pattern to get past this, check
  that the token IDs still match the original.
- **Check numbers.** Mistral's Tekken groups digits from the right (`1`, `771`).
  A plain `\p{N}{1,3}` groups from the left (`177`, `1`). The token count is the
  same, the IDs are not, and answers get worse without any error. Compare IDs
  for runs of 1 to 7 digits.
  [`tools/test-nemochonk-digits.py`](../tools/test-nemochonk-digits.py) is an
  example.

## Rows, slots and memory

These mistakes crash the GPU or mix up conversations. They rarely show with one
client.

- **Never compute a state address from the row number.** Loom gives each row a
  storage slot, and the two can stop matching after a request is cancelled or a
  cached prompt is restored. Read the address from the origins table that
  `encode_state` fills. In generated packages, column 0 is the state to read and
  column 1 the state to write. `row * stride` can reach memory that is unmapped
  or belongs to another conversation.
- **Copy the state when the two differ.** After a fork or a restore, the reader
  and the writer are different slots.
- **Handle every row count from 1 to `max_sessions`,** with drafting on.
- **Keep K and V in Loom's paged cache,** not in the per-row recurrent state.
  Loom copies the whole recurrent state on every save. In NemoChonk, moving K, V
  and the index keys cut a saved 2,000-token prompt from 6.46 GB to a
  calculated 53 MB.
- **Leave room for the system.** halogen gives the program 85% of memory, and at
  most 110 GB.

## Sampling

- **Apply what you parse.** Reading `temperature`, `top_p`, `top_k` and `seed`
  in `control.loom` is not enough. The kernel that picks the token has to use
  them, and so does the check that accepts a drafted token.
- **`min_p`:** if your program applies it, declare it in the card.
- **Penalties, `logit_bias` and JSON schema output** come from halogen's sampler
  overlay, which works with most generated packages. If it does not fit yours,
  those options are refused by name and the program still serves. See
  [what works on a Loom program](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/loom.md#what-works-on-a-loom-program).

## Test it on halogen

The server needs the weights inside the package folder, at the paths the card
names. Weights must never be in the repository, so test a copy outside it.
Either copy your program folder and download the weights into the copy, or push
your branch and let the installer do both:

```bash
python3 tools/install.py <author>/<program> --repo <your fork's URL> --ref <your branch>
```

Start the copy with the command in the
[README](../README.md#run-a-prepared-program-manually). Mount the copy instead
of the repository folder, and use a released image version rather than `latest`.
Do not set `HALOGEN_LOOM_MODE` or mount a tokenizer: a good package needs
neither.

**1. Read the startup log.** Look for `serving the Loom program`, the
line that says native mode was picked, and a `ready in` line with your rows,
context and session limit.

**2. Start it with fewer sessions too.** Run once as shipped and once with
`HALOGEN_KV_SLOTS=2`. A session limit changes the sizes your kernels are
compiled for, and a program that starts with one value
[can fail to compile with another](https://github.com/peonist-ai/halogen-flash-server/issues/339).

**3. Send requests.**

```bash
URL=http://127.0.0.1:8731
MODEL='<author>/<program>'
ask() { curl -sS "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$1"; echo; }

curl -sS "$URL/health"; echo

# Sampling: the first two match, the other three should not all match
for s in 1 2; do ask '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Write a two-line poem."}],"max_tokens":512,"temperature":0,"seed":'$s'}'; done
for s in 1 2 3; do ask '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Write a two-line poem."}],"max_tokens":512,"temperature":1,"seed":'$s'}'; done

# Tools: finish_reason is tool_calls and content holds no markers
ask '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":512,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'

# More clients than rows: every request answers and the server stays up
for i in $(seq 8); do ask '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Count from 1 to 200."}],"max_tokens":1024}' > "reply-$i.json" & done; wait

# Cancelled requests: the later replies are still correct (curl reports the timeouts)
for i in 1 2 3; do
  curl -m 2 -sSN "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"'"$MODEL"'","stream":true,"messages":[{"role":"user","content":"Write a long story."}],"max_tokens":2048}' > /dev/null &
  ask '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What is 17 + 25?"}],"max_tokens":512}'
done; wait
```

In `/health`, the `loom` block shows the mode, call format, thinking and images
halogen found. Check that they match your model.

**4. Try a long conversation.** Send a prompt longer than `prefill_capacity`
twice. The second reply should be the same at temperature 0, and
`usage.prompt_tokens_details.cached_tokens` should be above 0. Then try a tool
call after 10,000 or more tokens: that is where a wrong tool format shows.

**5. Compare with the original model.** Run some prompts with known answers
against a reference such as transformers or llama.cpp. Fluent text is not proof
that the math is right.

Write the image version and what you ran in `tested_with`.

To publish speeds, add `reported` to `provenance.json`. Its `weights` block
names the variant and the pinned repositories that you loaded for the run. See
[CONTRIBUTING.md](../CONTRIBUTING.md#provenancejson).

## When something goes wrong

| What you see | Likely cause |
| --- | --- |
| `select a preset explicitly` at startup | Several presets and no `HALOGEN_LOOM_PRESET` |
| `unknown group type (?` at startup | A lookahead that Loom's tokenizer does not support |
| 400 on `tools` | `chat.call_format` is `none` or missing |
| Tool calls or `[THINK]` in the reply text | The markers are special, or `control.loom` does not parse them |
| Every seed gives the same reply | The kernels ignore the sampling settings |
| `DATA_LOSS; text row N` when clients join | More rows than the kernels support: set `max_sessions` |
| `DATA_LOSS` on `gpu.event_wait`, page faults in the kernel log | Often a state address computed from the row number |
