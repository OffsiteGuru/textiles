"""Optional WMMA prompt attention for the 2048-token expert WMMA graph.

The persistent key and value arrays stay FP32. The matrix instructions use
FP16 inputs and FP32 accumulators. Rounding can change replies.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


# Only replace the measured FP32 attention implementation. Do not silently
# discard arithmetic or layout changes made by an earlier pass.
ORIGINAL = {
    "scores": "e98e55fc64c234df1af245be42f12742d6173dc8eb6a81aad69f58a8f43b9dcb",
    "softmax": "e4b10300faa176eeb7ba66dca6cfa7b898fd0fd97fad812e9f7e337487a91606",
    "value": "50f6c1758faeb14a98575e0547644d3fcd58b079fc7fe8908a9904e99990141c",
}
EXPORT = re.compile(r'(?ms)^kernel\.def export\("dsa64_(scores|softmax|value)"\).*?^}$')
PROMPT = "  scf.if %prompt {\n"
DECODE = "\n  } else {"
TRIPLE = re.compile(
    r"(?m)^  kernel\.launch @dsa64_scores\((%slice\w+), (%slice\w+), (%store\d+), (%scratch\d+), (%scratch\d+)\)"
    r" : \(view<256xi8>, view<1048576xi8>, view<8650752xf32>, buffer, buffer\)\n"
    r"  kernel\.launch @dsa64_softmax\(\5, (%scratch\d+)\) : \(buffer, buffer\)\n"
    r"((?:  %slice\w+ = (?:index\.constant|buffer\.view) [^\n]+\n)*)"
    r"  kernel\.launch @dsa64_value\(\1, \6, (%store\d+), \4, (%slice\w+)\)"
    r" : \(view<256xi8>, buffer, view<8650752xf32>, buffer, view<1048576xi8>\)$"
)


def kernel():
    return Path(__file__).with_name("wmma_attention_src").joinpath("dsa64_wmma.loom").read_text()


def apply(src):
    """Fuse only the score, softmax and value launches in the prompt branch."""
    if src.count(PROMPT) != 1 or '"ppw2.' not in src or "@dsa64_wmma" in src:
        raise ValueError("Run once after wmma_prefill.configure")
    head, branches = src.split(PROMPT)
    prompt, decode = branches.split(DECODE, 1)
    exports = list(EXPORT.finditer(head))
    if len(exports) != 3 or {m[1]: sha256(m[0].encode()).hexdigest() for m in exports} != ORIGINAL:
        raise ValueError("Expected the 64-row FP32 attention kernels")
    body = kernel()
    head = EXPORT.sub(lambda m: body if m[1] == "scores" else "", head)
    uses = Counter()

    def fuse(m):
        pos, query, keys, ids, scores, probs, slices, values, out = m.groups()
        uses[scores, probs] += 1
        # The destination view must be in scope before the fused launch.
        return (
            f"{slices}  kernel.launch @dsa64_wmma({pos}, {query}, {keys}, {values}, {ids}, {out})"
            " : (view<256xi8>, view<1048576xi8>, view<8650752xf32>, view<8650752xf32>, buffer, view<1048576xi8>)"
        )

    prompt = TRIPLE.sub(fuse, prompt)
    if len(uses) != 8 or set(uses.values()) != {32}:
        raise ValueError("Expected 32 attention slices in each of eight layers")
    scratch = {buf for pair in uses for buf in pair}
    if len(scratch) != 16:
        raise ValueError("Unexpected shared attention buffers")
    for buf in scratch:
        alloc = (
            f"  {buf}b = index.constant 8388608 : offset\n"
            f"  {buf} = buffer.alloca<global> align(256) {buf}b : buffer\n"
        )
        if prompt.count(alloc) != 1:
            raise ValueError(f"Unexpected allocation for {buf}")
        prompt = prompt.replace(alloc, "")
        if re.search(buf + r"b?\b", prompt):
            raise ValueError(f"Attention scratch still in use: {buf}")
    result = head + PROMPT + prompt + DECODE + decode
    if re.search(r"@dsa64_(scores|softmax|value)\b", result):
        raise ValueError("Unexpected use of prompt attention outside the matched launches")
    return result


def configure(package):
    """Apply after wmma_prefill.configure. No new weights or manifest edits."""
    package = Path(package)
    card = json.loads((package / "model.json").read_text())
    files = card["variants"]["native"]["services"]["chat"]["parameters"]["model"]["files"]
    if card["presets"]["chat"]["execution"]["prefill_capacity"] != 2048 or not any(
        f["path"] == "parameter/ppw2.safetensors" for f in files
    ):
        raise ValueError("--experimental-wmma-attention requires --experimental-wmma")
    program = package / "program/llm.loom"
    program.write_text(apply(program.read_text()))
