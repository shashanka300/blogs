"""Store one pass per old token in a looped model, except for one layer.

python loop_cache.py      (standard library only, reads results.csv next to this file)
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

PASSES = 4          # how many times the model loops
WINDOW = 16         # the newest tokens keep every pass
PINNED = 4          # so do the first few tokens


def pass_to_read(loop: int, layer: int, position: int, now: int) -> int:
    """Which stored pass should `loop` read for the token at `position`? (all counts start at 0)"""
    if now - position < WINDOW or position < PINNED:
        return loop                 # recent and first tokens: everything is still there
    if loop == 0 and layer == 0:
        return 0                    # the one exception
    return PASSES - 1               # everything else reads the last pass


def cache_gib(tokens: int, layers: int = 24, kv_heads: int = 16, head_dim: int = 128, bytes_each: int = 2) -> dict:
    """Cache size for Ouro-1.4B by default. Change the numbers for your model."""
    one_layer = kv_heads * head_dim * 2 * bytes_each            # keys and values, one token, one pass
    kept_whole = min(tokens, WINDOW + PINNED)
    all_passes = tokens * layers * PASSES * one_layer
    last_only = all_passes - (tokens - kept_whole) * layers * (PASSES - 1) * one_layer
    exception = (tokens - kept_whole) * one_layer
    return {name: size / 2**30 for name, size in
            (("all passes", all_passes), ("last pass only", last_only), ("last pass + one layer", last_only + exception))}


def paired_p(only_a: int, only_b: int) -> float:
    """Exact two-sided test on the problems where exactly one method is right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)


if __name__ == "__main__":
    print("Ouro-1.4B cache for 32,768 tokens")
    for name, gib in cache_gib(32768).items():
        print(f"  {name:22s} {gib:5.2f} GiB")

    runs = defaultdict(dict)
    with open(Path(__file__).with_name("results.csv"), newline="") as f:
        for r in csv.DictReader(f):
            runs[r["setting"], r["storage"]][int(r["problem"])] = r

    for setting in ("full depth", "exit 0.3", "exit 0.5"):
        fix = runs[setting, "copy, window 16 + first layer"]
        print(f"\n{setting}, correct out of {len(fix)}")
        for (s, storage), rows in runs.items():
            if s != setting:
                continue
            right = sum(int(r["correct"]) for r in rows.values())
            memory = sum(float(r["memory"]) for r in rows.values()) / len(rows)
            ran_on = sum(int(r["hit_length_limit"]) for r in rows.values())
            a = sum(fix[i]["correct"] > rows[i]["correct"] for i in rows)
            b = sum(fix[i]["correct"] < rows[i]["correct"] for i in rows)
            print(f"  {storage:36s} {right:2d}   memory {memory:4.0%}   never finished {ran_on:2d}"
                  f"   one-layer fix alone right {a:2d}, this alone right {b:2d}, p = {paired_p(a, b):.2g}")
