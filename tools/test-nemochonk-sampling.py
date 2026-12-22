"""Check that NemoChonk honors temperature, top_k and seed on an idle Halogen server.

Greedy replies must not depend on the seed. Replies at temperature 1 must
depend on it, repeat for the same seed, and match greedy when top_k is 1.
Use --lanes to repeat the seed check with four concurrent requests, which
take different kernels from a single request.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from urllib.request import Request, urlopen

PROMPT = "Invent a village that does not exist. Name it, then describe its strangest custom."


def ask(url, seed, temperature, **options):
    body = dict(model="Quat3rnion/nemochonk", messages=[dict(role="user", content=PROMPT)],
                reasoning_effort="low", max_tokens=160, seed=seed, temperature=temperature, **options)
    req = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as response:
        result = json.load(response)
    msg = result["choices"][0]["message"]
    fields = [msg.get("reasoning_content") or "", msg.get("content") or ""]
    assert any(fields), "empty reply"
    digest = hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:16]
    print(f"temperature {temperature} seed {seed} {options or ''} {digest} {''.join(fields)[:60]!r}")
    return digest


def check(url):
    ask(url, 1, 0)  # Fill the prefix cache, so every reply below starts from the same state.
    greedy = {ask(url, seed, 0) for seed in (1, 2)}
    sampled = [ask(url, seed, 1.0) for seed in range(1, 6)]
    repeat = ask(url, 1, 1.0)
    top1 = ask(url, 3, 1.0, top_k=1)
    failures = []
    if len(greedy) != 1:
        failures.append("greedy replies depend on the seed")
    if len(set(sampled)) == 1:
        failures.append("temperature 1 gives one reply for five seeds"
                        + (", the greedy one: temperature is ignored" if set(sampled) == greedy else ""))
    if repeat != sampled[0]:
        failures.append("the same seed gives two replies")
    if top1 not in greedy:
        failures.append("top_k 1 differs from greedy")
    return failures


def lanes(url):
    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(lambda seed: ask(url, seed, 1.0), range(1, 5)))
    return ["four concurrent seeds give one reply"] if len(set(replies)) == 1 else []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--lanes", action="store_true")
    args = parser.parse_args()
    failures = (lanes if args.lanes else check)(f"http://127.0.0.1:{args.port}")
    for failure in failures:
        print("FAIL:", failure)
    if failures:
        raise SystemExit(1)
    print("OK")
