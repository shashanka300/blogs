"""Two ways to say "keep 50% of the cache", and what each did to the same set of eviction rules.

python budget_check.py      (standard library only, reads results.csv next to this file)
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

WINDOW, PINNED = 16, 4      # the last 16 tokens and the first 4 are never evicted


def moving_budget(share: float, tokens_so_far: int) -> int:
    """Keep a share of the old tokens seen SO FAR. Tiny when the answer starts."""
    return math.ceil(share * max(0, tokens_so_far - WINDOW - PINNED))


def fixed_budget(share: float, final_length: int) -> int:
    """One constant number of slots for the whole run."""
    return math.ceil(share * max(1, final_length - WINDOW - PINNED))


def paired_p(only_a: int, only_b: int) -> float:
    """Exact two-sided test on the problems where exactly one rule is right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)


def load() -> dict:
    """{(test, rule, share kept): {problem: (correct, memory)}}"""
    runs = defaultdict(dict)
    with open(Path(__file__).with_name("results.csv"), newline="") as f:
        for r in csv.DictReader(f):
            runs[r["test"], r["rule"], float(r["kept"])][int(r["problem"])] = (int(r["correct"]), float(r["memory"]))
    return runs


def table(runs: dict, test: str, share: float, problems: set) -> None:
    ours = runs[test, "learned", share]
    print(f"\n{test}, keep {share:.0%}, {len(problems)} problems")
    for (t, rule, s), rows in sorted(runs.items()):
        if t != test or s not in (share, 1.0):
            continue
        right = sum(rows[i][0] for i in problems)
        memory = sum(rows[i][1] for i in problems) / len(problems)
        line = f"  {rule:28s} {right:3d}   memory {memory:4.0%}"
        if s != 1.0 and rule != "learned":
            a = sum(ours[i][0] > rows[i][0] for i in problems)
            b = sum(ours[i][0] < rows[i][0] for i in problems)
            line += f"   learned alone right {a:2d}, this alone right {b:2d}, p = {paired_p(a, b):.2g}"
        print(line)


if __name__ == "__main__":
    question, answer = 97, 298      # medians of the 60 short problems
    can_be_evicted = question - WINDOW - PINNED
    print(f"A {question}-token question: {can_be_evicted} of its tokens can be evicted when the answer starts.")
    for share in (0.25, 0.5):
        print(f"  keep {share:.0%}: moving budget has {moving_budget(share, question):3d} slots, "
              f"fixed budget has {fixed_budget(share, question + answer):3d}")

    runs = load()
    all_short = set(runs["short, moving budget", "learned", 0.5])
    same_60 = set(runs["short, fixed budget", "learned", 0.5])
    long_40 = set(runs["long, fixed budget", "learned", 0.25])
    table(runs, "short, moving budget", 0.5, all_short)
    table(runs, "short, moving budget", 0.5, same_60)
    table(runs, "short, fixed budget", 0.25, same_60)
    table(runs, "short, fixed budget", 0.5, same_60)
    table(runs, "long, fixed budget", 0.1, long_40)
    table(runs, "long, fixed budget", 0.25, long_40)
