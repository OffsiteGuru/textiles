"""Check NemoChonk text retention against an isolated, idle Halogen server.

Run once on an empty cache, then restart with the same disk mount and pass
--restore DIGEST with the printed response digest. Use --lanes on an idle
server for four concurrent conversations and a mixed-history replay.
Use a private test cache: these requests can evict existing entries.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from time import perf_counter
from urllib.request import Request, urlopen


def stats(url):
    with urlopen(url + "/cache", timeout=15) as response:
        return json.load(response)


def prompt(key):
    text = (f"Archive {key}: use this code as the passkey.\n"
            + "".join(f"Log {j}: The team returned the blue cart to storage and closed the door.\n"
                      for j in range(330))
            + "What is the passkey? Reply with only the passkey.")
    return [dict(role="user", content=text)]


def ask(url, messages, key):
    body = dict(model="Quat3rnion/nemochonk", seed=42, temperature=0, max_tokens=512,
                messages=messages)
    req = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(req, timeout=240) as response:
        result = json.load(response)
    elapsed = perf_counter() - start
    usage = result["usage"]
    count = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    choice = result["choices"][0]
    assert choice["finish_reason"] == "stop", choice["finish_reason"]
    msg = choice["message"]
    assert msg["content"].strip() == key, "wrong passkey"
    fields = [msg.get("reasoning_content") or "", msg["content"]]
    digest = hashlib.sha256(json.dumps(fields).encode()).hexdigest()
    print(f"{cached}/{count} cached, {elapsed:.2f}s, response {digest}")
    return count, cached, digest, msg


def lanes(url):
    keys = [f"PINE-4{i}729" for i in range(4)]
    chats = [prompt(key) for key in keys]
    with ThreadPoolExecutor(4) as pool:
        for phase in ("initial", "follow", "mixed", "intact"):
            if phase == "mixed":
                # Simulate a client dropping the last reply's reasoning.
                assert chats[-1][-2].pop("reasoning_content")
            print(phase)
            jobs = [pool.submit(ask, url, chat, key) for chat, key in zip(chats, keys)]
            for chat, job in zip(chats, jobs):
                count, cached, _, msg = job.result()
                if phase in ("follow", "intact"):
                    assert count - cached < 64, "full history failed to resume"
                chat += [msg, dict(role="user", content="What was the same passkey? Give just the code.")]


def check(url, restore):
    key = "PINE-00729"
    before = stats(url)
    count, cached, digest, _ = ask(url, prompt(key), key)
    first = stats(url)
    assert count > 4096
    if restore:
        assert digest == restore, "disk response differs from the original cold response"
        assert cached >= 4096, "restart did not reuse the prefix"
        assert first["disk"]["hits"] > before["disk"]["hits"], "not a disk hit"
    else:
        assert cached == 0, "start with an empty test cache"
        if first.get("disk", {}).get("on"):
            assert first["disk"]["persisted"] > before["disk"]["persisted"]
            records, size = (first["disk"][k] - before["disk"][k] for k in ("persisted", "persisted_bytes"))
            print(f"{records} records, {size / records / 1e6:.1f} MB each")
            # About 40 MB plus 6,120 bytes per token, with room for the reply and headers.
            assert size / records < 64e6 + 6120 * (count + 512), "saved records do not shrink with the prompt"
    count2, reused, digest2, _ = ask(url, prompt(key), key)
    after = stats(url)
    assert (count2, digest2) == (count, digest), "reply changed after reuse"
    assert reused >= 4096, "repeated prompt was cold"
    assert after["loom"]["prefill_tokens"] - first["loom"]["prefill_tokens"] == count - reused
    assert after.get("disk", {}).get("hits", 0) == first.get("disk", {}).get("hits", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore", metavar="DIGEST")
    mode.add_argument("--lanes", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if args.lanes:
        lanes(url)
    else:
        check(url, args.restore)
