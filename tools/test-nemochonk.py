"""Check the native launch and decoded Mistral wire format without weights."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

from install import NEMO, ROOT, launch, weight_variants, weights


package = ROOT / "programs" / NEMO
tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
response = '[THINK]check[/THINK][TOOL_CALLS]lookup[CALL_ID]abc[ARGS]{"id":1}[TOOL_CALLS]ping[ARGS]{}'
ids = tokenizer.encode(response).ids
assert [i for i in ids if i < 1000] == [34, 35, 9, 33, 32, 9, 32]
assert tokenizer.decode(ids) == response, tokenizer.decode(ids)

config = json.loads((package / "llm_config.json").read_text())
chat = config["chat"]
assert chat["call_format"] == "mistral_v15" and chat["call_marker"] == "[TOOL_CALLS]"
assert chat["thinking"] == "always"
assert tokenizer.encode(chat["think_end"]).ids == [tokenizer.token_to_id(chat["think_close"])]
assert config["eos_id"] == tokenizer.token_to_id(chat["terminal"])
assert chat["reasoning_effort_default"] == "high"
for effort in ("low", "high", "max"):
    assert effort in chat["reasoning_efforts"]
    settings = json.dumps({"reasoning_effort": effort})
    assert chat["reasoning_instructions"][effort] == f"[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS]"

card = json.loads((package / "model.json").read_text())
assert card["presets"]["chat"]["execution"]["max_sessions"] == 4
assert card["services"]["chat"]["components"]["image"]["version"] == 1
assert config["vision"]["family"] == "pixtral"
for marker, token_id in config["vision"]["markers"].items():
    assert tokenizer.token_to_id(f"[{marker.upper()}]") == token_id
variants = weight_variants(card)
assert list(variants) == ["stock", "abliterated"]
for variant, origin in variants.items():
    repo, revision, paths = weights(card, origin, None)
    assert ("-abliterated-" in repo) == (variant == "abliterated")
    assert len(paths) == len(set(paths)) == 32 and "parameter/vision.safetensors" in paths
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / variant
        subprocess.run([sys.executable, package / "variants/export.py", dest,
                        "--variant", variant], check=True)
        exported = json.loads((dest / "model.json").read_text())
        suffix = "_abliterated" if variant == "abliterated" else ""
        assert exported["origins"] == {
            "prepared": origin, "checkpoint": card["origins"]["checkpoint" + suffix]}
        assert (dest / "program/vision_encoder.loom").is_file()

cmd = launch(NEMO, Path("/models/nemochonk"))
assert "HALOGEN_LOOM_MODE=native" in cmd
assert not any(arg.startswith(("HALOGEN_TOKENIZER=", "HALOGEN_TEMPLATE_UNCHECKED=",
                               "HALOGEN_ENABLE_THINKING=0")) for arg in cmd)

# Run the package's own chat exports on the host, without loading the model.
expected = [{"type": "function", "function": {"name": name, "arguments": args}}
            for name, args in [("lookup", '{"id":1}'), ("ping", "{}")]]
calls = response.split("[/THINK]")[1]
module = (package / "program/control.loom").read_text()
for key, text in {"calls": calls, "reply": response, "partial": "ok[TOOL_CA",
                  "expected": json.dumps(expected, separators=(",", ":"))}.items():
    module += f'\nglobal.rodata.def @test_{key} = bytes("{text.encode().hex()}")\n'
module += """
func.def public @test_policy() -> (i32, i64, i64, i64) {
  %reply = global.load @test_reply : buffer
  %tail = global.load @test_calls : buffer
  %want = global.load @test_expected : buffer
  %zero = scalar.constant 0 : i64
  %stream = scalar.constant 0 : i32
  %prompt, %state = func.call @chat_end(%zero) : (i64) -> (buffer, i64)
  %k, %b, %e, %s = func.call @output_next(%reply, %zero, %state, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %kind, %begin, %end, %next = func.call @output_next(%reply, %e, %s, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %got = func.call @parse_tools(%want, %tail, %zero) : (buffer, buffer, i64) -> (buffer)
  %same = func.call @equal(%got, %want) : (buffer, buffer) -> (i1)
  %ok = scalar.extui %same : i1 to i32
  func.return %ok, %kind, %begin, %end : i32, i64, i64, i64
}

func.def public @test_stream() -> (i64, i64) {
  %partial = global.load @test_partial : buffer
  %calls = global.load @test_calls : buffer
  %zero = scalar.constant 0 : i64
  %stream = scalar.constant 0 : i32
  %final = scalar.constant 1 : i32
  %k, %b, %e, %s = func.call @output_next(%partial, %zero, %zero, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %kind, %begin, %end, %next = func.call @output_next(%calls, %zero, %zero, %final) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  func.return %e, %end : i64, i64
}

check.case public @native_chat {
  %ok, %kind, %begin, %end = func.call @test_policy() : () -> (i32, i64, i64, i64)
  %one = check.literal value(1) : i32
  %reasoning = check.literal value(2) : i64
  %start = check.literal value(7) : i64
  %stop = check.literal value(12) : i64
  check.expect.equal actual(%ok) expected(%one) : i32
  check.expect.equal actual(%kind) expected(%reasoning) : i64
  check.expect.equal actual(%begin) expected(%start) : i64
  check.expect.equal actual(%end) expected(%stop) : i64
  %visible, %consumed = func.call @test_stream() : () -> (i64, i64)
  %two = check.literal value(2) : i64
  %zero = check.literal value(0) : i64
  check.expect.equal actual(%visible) expected(%two) : i64
  check.expect.equal actual(%consumed) expected(%zero) : i64
  check.return
}
"""
subprocess.run(["loom-test", "-"], input=module, text=True, check=True)
