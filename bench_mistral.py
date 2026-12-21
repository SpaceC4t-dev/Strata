#!/usr/bin/env python3
"""Measure Compact on localhost. Emit one JSON record per request."""
import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "nemochonk-compact"
URL = "http://127.0.0.1:8080"
TOPICS = [
    "Explain how to implement a bounded LRU cache in Python and give a working example.",
    "Explain why leaves change color in autumn in detail.",
    "Explain how to implement a bounded LRU cache in Python and give a working example.",
]


def post(path, **body):
    request = Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def long_prompt(target):
    # Deterministic, unique records. Calibrate with the running model's tokenizer.
    lines = [f"Record {i}: station {i * 73 % 997}, reading {i * 31 % 101}.\n"
             for i in range(target // 5)]
    count = target // 14
    for _ in range(5):
        prompt = "".join(lines[:count]) + "Summarize the data and propose a validation algorithm."
        size = post("/tokenize", prompt=prompt)["count"]
        if abs(size - target) < 16:
            return prompt
        count = round(count * target / size)
    raise RuntimeError(f"Unable to size prompt: {size} vs {target}")


def counters(pid):
    io = Path(f"/proc/{pid}/io").read_text().splitlines()
    disk = next(int(x.split()[1]) for x in io if x.startswith("read_bytes:"))
    return disk, *[int(x.split()[1]) for x in Path("/proc/vmstat").read_text().splitlines()
                   if x.startswith("pswp")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--suite", choices=["short", "long", "all"], default="all")
    args = parser.parse_args()
    pid, = [p.parent.name for p in Path("/proc").glob("[0-9]*/comm")
            if p.read_text().startswith("strata-nemo")]
    env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    settings = [v.decode() for v in env if v.startswith((b"NCX_CPU_EXPERTS=", b"NCX_CPU_ADMIT=",
                                                         b"NCX_PP_CHUNK=", b"NCX_CPU_MAX_PINNED=", b"NCX_RAM_KEEP_GIB="))]
    tests = [] if args.suite == "long" else list(enumerate(TOPICS))
    if args.suite != "short":
        tests.extend((size, None) for size in (4096, 16384))
    for case, prompt in tests:
        prompt = prompt or long_prompt(case)
        before = counters(pid)
        start = time.monotonic()
        result = post("/v1/chat/completions", model=MODEL, temperature=0, max_tokens=args.max_tokens,
                      messages=[{"role": "user", "content": prompt}])
        seconds = time.monotonic() - start
        disk, sin, sout = [a-b for a, b in zip(counters(pid), before)]
        t = result["timings"]
        print(json.dumps(dict(label=args.label, case=case, settings=settings,
                              prompt=t["prompt_n"], cached=t["cache_n"], generated=t["predicted_n"],
                              prefill_ms=t["prompt_ms"], prefill=t["prompt_per_second"], decode=t.get("predicted_per_second") if t["predicted_n"] > 1 else None,
                              seconds=round(seconds, 3), disk_MiB=round(disk/2**20),
                              swap_in_pages=sin, swap_out_pages=sout)), flush=True)


if __name__ == "__main__":
    main()
